from __future__ import annotations

import torch
import torch.nn.functional as F
from jaxtyping import Float, Integer
from sf3d.models.utils import dot
from torch import Tensor

from lightx2v_platform.ops.sf3d import BAKER_DEVICE, UV_DEVICE, Unwrapper


class Mesh:
    def __init__(self, v_pos: Float[Tensor, "Nv 3"], t_pos_idx: Integer[Tensor, "Nf 3"]) -> None:
        self.v_pos: Float[Tensor, "Nv 3"] = v_pos
        self.t_pos_idx: Integer[Tensor, "Nf 3"] = t_pos_idx

    def _compute_vertex_normal(self):
        i0 = self.t_pos_idx[:, 0]
        i1 = self.t_pos_idx[:, 1]
        i2 = self.t_pos_idx[:, 2]

        v0 = self.v_pos[i0, :]
        v1 = self.v_pos[i1, :]
        v2 = self.v_pos[i2, :]

        face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)

        # Splat face normals to vertices
        v_nrm = torch.zeros_like(self.v_pos)
        v_nrm.scatter_add_(0, i0[:, None].repeat(1, 3), face_normals)
        v_nrm.scatter_add_(0, i1[:, None].repeat(1, 3), face_normals)
        v_nrm.scatter_add_(0, i2[:, None].repeat(1, 3), face_normals)

        # Normalize, replace zero (degenerated) normals with some default value
        v_nrm = torch.where(dot(v_nrm, v_nrm) > 1e-20, v_nrm, torch.as_tensor([0.0, 0.0, 1.0]).to(v_nrm))
        v_nrm = F.normalize(v_nrm, dim=1)

        return v_nrm

    def _compute_vertex_tangent(self):
        vn_idx = [None] * 3
        pos = [None] * 3
        tex = [None] * 3
        for i in range(3):
            pos[i] = self.v_pos[self.t_pos_idx[:, i]]
            tex[i] = self.v_tex[self.t_pos_idx[:, i]]
            # t_nrm_idx is always the same as t_pos_idx
            vn_idx[i] = self.t_pos_idx[:, i]

        tangents = torch.zeros_like(self.v_nrm)
        tansum = torch.zeros_like(self.v_nrm)

        # Compute tangent space for each triangle
        duv1 = tex[1] - tex[0]
        duv2 = tex[2] - tex[0]
        dpos1 = pos[1] - pos[0]
        dpos2 = pos[2] - pos[0]

        tng_nom = dpos1 * duv2[..., 1:2] - dpos2 * duv1[..., 1:2]

        denom = duv1[..., 0:1] * duv2[..., 1:2] - duv1[..., 1:2] * duv2[..., 0:1]

        # Avoid division by zero for degenerated texture coordinates
        denom_safe = denom.clip(1e-6)
        tang = tng_nom / denom_safe

        # Update all 3 vertices
        for i in range(3):
            idx = vn_idx[i][:, None].repeat(1, 3)
            tangents.scatter_add_(0, idx, tang)  # tangents[n_i] = tangents[n_i] + tang
            tansum.scatter_add_(0, idx, torch.ones_like(tang))  # tansum[n_i] = tansum[n_i] + 1
        # Also normalize it. Here we do not normalize the individual triangles first so larger area
        # triangles influence the tangent space more
        tangents = tangents / tansum

        # Normalize and make sure tangent is perpendicular to normal
        tangents = F.normalize(tangents, dim=1)
        tangents = F.normalize(tangents - dot(tangents, self.v_nrm) * self.v_nrm)

        return tangents

    @torch.no_grad()
    def unwrap_uv(self, island_padding: float = 0.02) -> None:
        normals = self._compute_vertex_normal()
        fast = getattr(self, "mlu_fast", None)
        uv, indices = Unwrapper()(self.v_pos.to(UV_DEVICE), normals.to(UV_DEVICE), self.t_pos_idx.to(UV_DEVICE), island_padding)

        # Duplicate seam vertices so each vertex has one UV coordinate.
        individual_vertices = self.v_pos[self.t_pos_idx].reshape(-1, 3)
        individual_faces = torch.arange(
            individual_vertices.shape[0],
            device=individual_vertices.device,
            dtype=self.t_pos_idx.dtype,
        ).reshape(-1, 3)
        uv_flat = uv[indices].reshape((-1, 2)).to(self.v_pos.device)

        self.v_pos = individual_vertices
        self.t_pos_idx = individual_faces
        self.v_tex = uv_flat
        if fast is not None and fast.corners:
            # After seam expansion every corner has a unique index. No reduction is needed.
            self.v_nrm, self.v_tng = _corner_frame(self.v_pos, self.v_tex)
            return
        self.v_nrm = self._compute_vertex_normal()
        self.v_tng = self._compute_vertex_tangent()


def _corner_frame(vertices, uvs):
    v0, v1, v2 = vertices.view(-1, 3, 3).unbind(1)
    t0, t1, t2 = uvs.view(-1, 3, 2).unbind(1)
    p, q = v1 - v0, v2 - v0
    a, b = t1 - t0, t2 - t0
    normal = torch.cross(p, q, dim=-1)
    default = normal.new_tensor([0.0, 0.0, 1.0])
    normal = F.normalize(torch.where(dot(normal, normal) > 1e-20, normal, default), dim=1)
    denominator = (a[:, :1] * b[:, 1:2] - a[:, 1:2] * b[:, :1]).clip(1e-6)
    tangent = F.normalize((p * b[:, 1:2] - q * a[:, 1:2]) / denominator, dim=1)
    tangent = F.normalize(tangent - dot(tangent, normal) * normal, dim=1)
    return tuple(t[:, None, :].expand(-1, 3, -1).reshape(-1, 3) for t in (normal, tangent))


class TextureBake:
    """Reuse the same raster and faces for all attributes of a mesh."""

    def __init__(self, baker, mesh, resolution):
        self.baker = baker
        self.faces = mesh.t_pos_idx.to(BAKER_DEVICE)
        fast = getattr(mesh, "mlu_fast", None)
        if fast is not None and fast.raster and resolution == 1024:
            from lightx2v_platform.ops.sf3d_fast.host.geometry import raster

            self.raster = raster(mesh.v_tex.to(BAKER_DEVICE), self.faces, resolution)
        else:
            self.raster = baker.rasterize(mesh.v_tex.to(BAKER_DEVICE), self.faces, resolution)
        self.mask = baker.get_mask(self.raster).to(mesh.v_pos.device)

    def interpolate(self, attributes):
        pixels = self.baker.interpolate(attributes.to(self.raster.device), self.raster, self.faces)
        return pixels.to(attributes.device)
