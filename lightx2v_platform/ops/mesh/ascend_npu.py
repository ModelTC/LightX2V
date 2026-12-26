"""Host-side boundary extraction for the Ascend TRELLIS decoder."""

from collections import defaultdict

import numpy as np
import torch

from . import torch_mesh


def _boundary_edges(faces):
    # Mesh extraction already returns CPU int32 indices. Pack undirected
    # pairs into one sortable key and only unpack edges occurring once.
    keys = np.empty((3, len(faces)), dtype=np.uint64)
    for axis in range(3):
        a, b = faces[:, axis], faces[:, (axis + 1) % 3]
        keys[axis] = np.minimum(a, b)
        keys[axis] <<= 32
        keys[axis] |= np.maximum(a, b).astype(np.uint64)
    keys = keys.ravel()
    keys.sort()
    changes = keys[1:] != keys[:-1]
    unique = np.ones(keys.size, dtype=bool)
    unique[:-1] = changes
    unique[1:] &= changes
    boundary = keys[unique]
    return torch.from_numpy(np.stack((boundary >> 32, boundary & 0xFFFFFFFF), axis=1).astype(np.int64))


def _closed_loops(edges):
    # Only boundary vertices need adjacency. Scan in key order to retain
    # the same loop starts, winding and center numbering as torch_mesh.
    neighbors = defaultdict(list)
    for index, (a, b) in enumerate(edges):
        neighbors[a].append(index)
        neighbors[b].append(index)

    available = [len(neighbors[a]) == len(neighbors[b]) == 2 for a, b in edges]
    for index, (start, current) in enumerate(edges):
        if not available[index] or start == current:
            continue
        loop = [index]
        available[index] = False
        while current != start:
            first, second = neighbors[current]
            following = second if first == loop[-1] else first
            if not available[following]:
                break
            available[following] = False
            loop.append(following)
            a, b = edges[following]
            current = b if a == current else a
        else:
            yield loop


def fill_mesh_holes(vertices, faces, max_hole_perimeter=3e-2):
    if vertices.device.type != "cpu" or faces.device.type != "cpu" or vertices.dtype != torch.float32 or faces.dtype != torch.int32:
        return torch_mesh.fill_mesh_holes(vertices, faces, max_hole_perimeter)

    boundary = _boundary_edges(faces.detach().numpy())
    centers = []
    fans = []
    for indices in _closed_loops(boundary.tolist()):
        loop = boundary[indices]
        a, b = vertices[loop[:, 0]], vertices[loop[:, 1]]
        if torch.linalg.vector_norm(a - b, dim=1).sum().item() < max_hole_perimeter:
            center = len(vertices) + len(centers)
            centers.append(((a + b) * 0.5).mean(dim=0))
            fans.append(torch.cat((loop.int(), faces.new_full((len(loop), 1), center)), dim=1))
    if not centers:
        return vertices, faces
    return torch.cat((vertices, torch.stack(centers))), torch.cat((faces, *fans))
