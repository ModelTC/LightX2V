# Adapted from Stability AI Stable Fast 3D; see LICENSE.md and THIRD_PARTY_LICENSES.txt.
from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from .camera import infer_camera
from .geometry import convert_data, dilate_fill, float32_to_uint8_np, normalize, scale_tensor
from .image import resize_condition
from .image_estimator import infer_image_estimator
from .isosurface import infer_isosurface
from .mesh import Mesh
from .network import infer_material, infer_upsample
from .triplane import detokenize_triplane, embed_triplane
from .vision import dinov2_image


def triplane_to_meshes(weights, triplanes: Float[Tensor, "B 3 Cp Hp Wp"]) -> list[Mesh]:
    meshes = []
    for i in range(triplanes.shape[0]):
        triplane = triplanes[i]
        grid_vertices = scale_tensor(weights.isosurface_helper._grid_vertices.to(triplanes.device), weights.isosurface_helper.points_range, weights.bbox)
        values = query_triplane(weights, grid_vertices, triplane)
        decoded = infer_material(weights.decoder, values, include=["vertex_offset", "density"])
        sdf = decoded["density"] - weights.cfg.isosurface_threshold
        deform = decoded["vertex_offset"].squeeze(0)
        mesh: Mesh = infer_isosurface(weights.isosurface_helper, sdf.view(-1, 1), deform.view(-1, 3) if deform is not None else None)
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
    camera_embeds: Optional[Float[Tensor, "B Nv Cc"]]
    camera_embeds = infer_camera(weights.camera_embedder, **batch)
    input_image_tokens: Float[Tensor, "B Nv Cit Nit"] = dinov2_image(weights.image_tokenizer.weights, rearrange(batch["rgb_cond"], "B Nv H W C -> B Nv C H W"), camera_embeds)
    input_image_tokens = rearrange(input_image_tokens, "B Nv C Nt -> B (Nv Nt) C", Nv=n_input_views)
    tokens: Float[Tensor, "B Ct Nt"] = embed_triplane(weights.tokenizer, batch_size)
    tokens = infer_fn(dict(hidden_states=tokens, encoder_hidden_states=input_image_tokens))
    direct_codes = detokenize_triplane(weights.tokenizer, tokens)
    scene_codes = infer_upsample(weights.post_processor, direct_codes)
    return scene_codes


def prepare_image(weights, image):
    img_cond = torch.from_numpy(np.asarray(image.resize((weights.cfg.cond_image_size, weights.cfg.cond_image_size))).astype(np.float32) / 255.0).float().clip(0, 1).to(weights.device)
    mask_cond = img_cond[:, :, -1:]
    rgb_cond = torch.lerp(torch.tensor(weights.cfg.background_color, device=weights.device)[None, None, :], img_cond[:, :, :3], mask_cond)
    return (mask_cond, rgb_cond)


def generate_mesh(weights, batch, bake_resolution: int, infer_fn) -> Tuple[List[trimesh.Trimesh], dict[str, Any]]:
    batch["rgb_cond"] = resize_condition(batch["rgb_cond"], weights.cfg.cond_image_size)
    batch["mask_cond"] = resize_condition(batch["mask_cond"], weights.cfg.cond_image_size)
    scene_codes = get_scene_codes(weights, batch, infer_fn)
    global_dict = {}
    if weights.image_estimator is not None:
        global_dict.update(infer_image_estimator(weights.image_estimator, batch["rgb_cond"] * batch["mask_cond"]))
    with torch.no_grad(), torch.autocast(device_type=scene_codes.device.type, enabled=False):
        scene_codes = scene_codes.float()
        meshes = triplane_to_meshes(weights, scene_codes)
        rets = []
        for i, mesh in enumerate(meshes):
            if mesh.v_pos.shape[0] == 0:
                rets.append(trimesh.Trimesh())
                continue
            mesh.unwrap_uv()
            rast = weights.baker.rasterize(mesh.v_tex, mesh.t_pos_idx, bake_resolution)
            bake_mask = weights.baker.get_mask(rast)
            pos_bake = weights.baker.interpolate(mesh.v_pos, rast, mesh.t_pos_idx)
            gb_pos = pos_bake[bake_mask]
            tri_query = query_triplane(weights, gb_pos, scene_codes[i])[0]
            decoded = infer_material(weights.decoder, tri_query, exclude=["density", "vertex_offset"])
            nrm = weights.baker.interpolate(mesh.v_nrm, rast, mesh.t_pos_idx)
            gb_nrm = F.normalize(nrm[bake_mask], dim=-1)
            decoded["normal"] = gb_nrm
            for k, v in global_dict.items():
                if k.startswith("decoder_"):
                    decoded[k.replace("decoder_", "")] = v[i]
            mat_out = {"albedo": decoded["features"], "roughness": decoded["roughness"], "metallic": decoded["metallic"], "normal": normalize(decoded["perturb_normal"]), "bump": None}
            for k, v in mat_out.items():
                if v is None:
                    continue
                if v.shape[0] == 1:
                    mat_out[k] = v[0]
                else:
                    f = torch.zeros(bake_resolution, bake_resolution, v.shape[-1], dtype=v.dtype, device=v.device)
                    if v.shape == f.shape:
                        continue
                    if k == "normal":
                        tng = weights.baker.interpolate(mesh.v_tng, rast, mesh.t_pos_idx)
                        gb_tng = tng[bake_mask]
                        gb_tng = F.normalize(gb_tng, dim=-1)
                        gb_btng = F.normalize(torch.cross(gb_nrm, gb_tng, dim=-1), dim=-1)
                        normal = F.normalize(mat_out["normal"], dim=-1)
                        tangent_matrix = torch.stack([gb_tng, gb_btng, gb_nrm], dim=-1)
                        normal_tangent = torch.bmm(tangent_matrix.transpose(1, 2), normal.unsqueeze(-1)).squeeze(-1)
                        normal_tangent = (normal_tangent * 0.5 + 0.5).clamp(0, 1)
                        f[bake_mask] = normal_tangent.view(-1, 3)
                        mat_out["bump"] = f
                    else:
                        f[bake_mask] = v.view(-1, v.shape[-1])
                        mat_out[k] = f

            def uv_padding(arr):
                if arr.ndim == 1:
                    return arr
                return dilate_fill(arr.permute(2, 0, 1)[None, ...].contiguous(), bake_mask.unsqueeze(0).unsqueeze(0), iterations=bake_resolution // 150).squeeze(0).permute(1, 2, 0).contiguous()  # noqa: B023 - applied synchronously to the current mesh

            verts_np = convert_data(mesh.v_pos)
            faces = convert_data(mesh.t_pos_idx)
            uvs = convert_data(mesh.v_tex)
            basecolor_tex = Image.fromarray(float32_to_uint8_np(convert_data(uv_padding(mat_out["albedo"])))).convert("RGB")
            basecolor_tex.format = "JPEG"
            metallic = mat_out["metallic"].squeeze().cpu().item()
            roughness = mat_out["roughness"].squeeze().cpu().item()
            if "bump" in mat_out and mat_out["bump"] is not None:
                bump_np = convert_data(uv_padding(mat_out["bump"]))
                bump_up = np.ones_like(bump_np)
                bump_up[..., :2] = 0.5
                bump_up[..., 2:] = 1
                bump_tex = Image.fromarray(float32_to_uint8_np(bump_np, dither=True, dither_mask=np.all(bump_np == bump_up, axis=-1, keepdims=True).astype(np.float32))).convert("RGB")
                bump_tex.format = "JPEG"
            else:
                bump_tex = None
            material = trimesh.visual.material.PBRMaterial(baseColorTexture=basecolor_tex, roughnessFactor=roughness, metallicFactor=metallic, normalTexture=bump_tex)
            tmesh = trimesh.Trimesh(vertices=verts_np, faces=faces, visual=trimesh.visual.texture.TextureVisuals(uv=uvs, material=material))
            rot = trimesh.transformations.rotation_matrix(np.radians(-90), [1, 0, 0])
            tmesh.apply_transform(rot)
            tmesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), [0, 1, 0]))
            tmesh.invert()
            rets.append(tmesh)
    return (rets, global_dict)
