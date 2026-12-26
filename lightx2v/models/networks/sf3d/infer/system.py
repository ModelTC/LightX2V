# Adapted from Stability AI Stable Fast 3D; see LICENSE.md and THIRD_PARTY_LICENSES.txt.
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image
from einops import rearrange
from jaxtyping import Float
from sf3d.models.utils import normalize
from torch import Tensor

from .camera import infer_camera
from .geometry import convert_data, dilate_fill, float32_to_uint8_np, scale_tensor
from .image import resize_condition
from .image_estimator import infer_image_estimator
from .isosurface import infer_isosurface
from .mesh import Mesh, TextureBake
from .network import infer_material, infer_upsample
from .triplane import detokenize_triplane, embed_triplane
from .vision import dinov2_image


def triplane_to_meshes(weights, triplanes: Float[Tensor, "B 3 Cp Hp Wp"]) -> list[Mesh]:
    meshes = []
    for i in range(triplanes.shape[0]):
        triplane = triplanes[i]
        grid_vertices = scale_tensor(weights.isosurface_helper._grid_vertices.to(triplanes.device), weights.isosurface_helper.points_range, weights.bbox)
        values = query_triplane(weights, grid_vertices, triplane)
        decoded = infer_material(weights.decoder, values, ("vertex_offset", "density"))
        sdf = decoded["density"] - weights.cfg.isosurface_threshold
        deform = decoded["vertex_offset"].squeeze(0)
        mesh: Mesh = infer_isosurface(weights.isosurface_helper, sdf.view(-1, 1), deform.view(-1, 3))
        mesh.v_pos = scale_tensor(mesh.v_pos, weights.isosurface_helper.points_range, weights.bbox)
        meshes.append(mesh)
    return meshes


def query_triplane(weights, positions: Float[Tensor, "*B N 3"], triplanes: Float[Tensor, "*B 3 Cp Hp Wp"]) -> Float[Tensor, "*B N F"]:
    triplanes = triplanes[None, ...]
    positions = positions[None, ...]
    positions = scale_tensor(positions, (-weights.cfg.radius, weights.cfg.radius), (-1, 1))
    indices2D: Float[Tensor, "B 3 N 2"] = torch.stack((positions[..., [0, 1]], positions[..., [0, 2]], positions[..., [1, 2]]), dim=-3).float()
    out: Float[Tensor, "B3 Cp 1 N"] = F.grid_sample(
        rearrange(triplanes, "B Np Cp Hp Wp -> (B Np) Cp Hp Wp", Np=3).float(), rearrange(indices2D, "B Np N Nd -> (B Np) () N Nd", Np=3).float(), align_corners=True, mode="bilinear"
    )
    out = rearrange(out, "(B Np) Cp () N -> B N (Np Cp)", Np=3)
    return out


def get_scene_codes(weights, batch, infer_fn) -> Float[Tensor, "B 3 C H W"]:
    batch_size, n_input_views = batch["rgb_cond"].shape[:2]
    camera_embeds = infer_camera(weights.camera_embedder, **batch)
    input_image_tokens: Float[Tensor, "B Nv Cit Nit"] = dinov2_image(weights.image_tokenizer.weights, rearrange(batch["rgb_cond"], "B Nv H W C -> B Nv C H W"), camera_embeds)
    input_image_tokens = rearrange(input_image_tokens, "B Nv C Nt -> B (Nv Nt) C", Nv=n_input_views)
    tokens: Float[Tensor, "B Ct Nt"] = embed_triplane(weights.tokenizer, batch_size)
    tokens = infer_fn({"hidden_states": tokens, "encoder_hidden_states": input_image_tokens})
    direct_codes = detokenize_triplane(weights.tokenizer, tokens)
    scene_codes = infer_upsample(weights.post_processor, direct_codes)
    return scene_codes


def prepare_image(weights, image):
    img_cond = torch.from_numpy(np.asarray(image.resize((weights.cfg.cond_image_size, weights.cfg.cond_image_size))).astype(np.float32) / 255.0).float().clip(0, 1).to(weights.device)
    mask_cond = img_cond[:, :, -1:]
    rgb_cond = torch.lerp(torch.tensor(weights.cfg.background_color, device=weights.device)[None, None, :], img_cond[:, :, :3], mask_cond)
    return (mask_cond, rgb_cond)


def _bake_texture(values, mask, pack=None, normal=False, metax_bake=None):
    texture = values.new_zeros((*mask.shape, 3))
    texture[mask] = values.reshape(-1, 3)
    image = texture.permute(2, 0, 1)[None].contiguous()
    if metax_bake is not None:
        return metax_bake(image, mask[None, None].contiguous(), normal)
    padded = dilate_fill(image, mask[None, None], iterations=mask.shape[0] // 150)
    if pack is not None:
        return pack(padded.squeeze(0), normal)
    return convert_data(padded.squeeze(0).permute(1, 2, 0).contiguous())


def generate_mesh(weights, batch, bake_resolution: int, infer_fn) -> tuple[list[trimesh.Trimesh], dict[str, Any]]:
    batch["rgb_cond"] = resize_condition(batch["rgb_cond"], weights.cfg.cond_image_size)
    batch["mask_cond"] = resize_condition(batch["mask_cond"], weights.cfg.cond_image_size)
    fast = getattr(weights, "mlu_fast", None)
    if fast is not None and fast.scene:
        scene_codes = fast.scene_codes(get_scene_codes, weights, batch, infer_fn)
    else:
        scene_codes = get_scene_codes(weights, batch, infer_fn)
    metax_bake = getattr(weights, "metax_bake", None) if bake_resolution == 1024 else None
    pack = None
    noise_state = None
    if fast is not None and fast.pack and bake_resolution == 1024:
        pack = fast.pack
        if fast.overlap and scene_codes.shape[0] == 1:
            from lightx2v_platform.ops.sf3d_fast.pack import prepare_noise

            noise_state = np.random.get_state()
            pack = prepare_noise(scene_codes.device)
    global_dict = infer_image_estimator(weights.image_estimator, batch["rgb_cond"] * batch["mask_cond"])
    with torch.autocast(device_type=scene_codes.device.type, enabled=False):
        scene_codes = scene_codes.float()
        meshes = triplane_to_meshes(weights, scene_codes)
        rets = []
        for i, mesh in enumerate(meshes):
            if mesh.v_pos.shape[0] == 0:
                # An empty mesh never consumes texture dither in the reference path.
                if noise_state is not None:
                    np.random.set_state(noise_state)
                rets.append(trimesh.Trimesh())
                continue
            if fast is not None:
                mesh.mlu_fast = fast
            mesh.unwrap_uv()
            bake = TextureBake(weights.baker, mesh, bake_resolution)
            bake_mask = bake.mask
            gb_pos = bake.interpolate(mesh.v_pos)[bake_mask]
            tri_query = query_triplane(weights, gb_pos, scene_codes[i])[0]
            decoded = infer_material(weights.decoder, tri_query, ("features", "perturb_normal"))
            gb_nrm = F.normalize(bake.interpolate(mesh.v_nrm)[bake_mask], dim=-1)
            gb_tng = F.normalize(bake.interpolate(mesh.v_tng)[bake_mask], dim=-1)
            gb_btng = F.normalize(torch.cross(gb_nrm, gb_tng, dim=-1), dim=-1)
            normal = F.normalize(normalize(decoded["perturb_normal"]), dim=-1)
            tangent_matrix = torch.stack([gb_tng, gb_btng, gb_nrm], dim=-1)
            normal_tangent = torch.bmm(tangent_matrix.transpose(1, 2), normal.unsqueeze(-1)).squeeze(-1)
            bump = (normal_tangent * 0.5 + 0.5).clamp(0, 1)

            if pack is not None or metax_bake is not None:
                base = _bake_texture(decoded["features"], bake_mask, pack, metax_bake=metax_bake)
                detail = _bake_texture(bump, bake_mask, pack, normal=True, metax_bake=metax_bake)
            else:
                base = float32_to_uint8_np(_bake_texture(decoded["features"], bake_mask))
                bump_np = _bake_texture(bump, bake_mask)
                dither_mask = np.all(bump_np == (0.5, 0.5, 1.0), axis=-1, keepdims=True).astype(np.float32)
                detail = float32_to_uint8_np(bump_np, dither_mask=dither_mask)
            basecolor_tex = Image.fromarray(base).convert("RGB")
            basecolor_tex.format = "JPEG"
            bump_tex = Image.fromarray(detail).convert("RGB")
            bump_tex.format = "JPEG"
            metallic = global_dict["decoder_metallic"][i].item()
            roughness = global_dict["decoder_roughness"][i].item()
            verts_np = convert_data(mesh.v_pos)
            faces = convert_data(mesh.t_pos_idx)
            uvs = convert_data(mesh.v_tex)
            material = trimesh.visual.material.PBRMaterial(baseColorTexture=basecolor_tex, roughnessFactor=roughness, metallicFactor=metallic, normalTexture=bump_tex)
            tmesh = trimesh.Trimesh(vertices=verts_np, faces=faces, visual=trimesh.visual.texture.TextureVisuals(uv=uvs, material=material))
            rot = trimesh.transformations.rotation_matrix(np.radians(-90), [1, 0, 0])
            tmesh.apply_transform(rot)
            tmesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), [0, 1, 0]))
            tmesh.invert()
            rets.append(tmesh)
    return (rets, global_dict)
