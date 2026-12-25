import torch

from lightx2v.common.ops.sparse.subdivision import PLAN, Subdivisions


def submanifold_conv3d(op, x, features, output):
    cache_key = f"torch_SubMConv3d_neighbor_cache_{op.kernel_size}_dilation{op.dilation}"
    neighbors = x.get_spatial_cache(cache_key)
    if neighbors is None:
        neighbors = op.neighbor_map(x.coords.to(features.device), op.kernel_size, op.dilation)
        x.register_spatial_cache(cache_key, neighbors)
    stacked_key = f"{cache_key}_stacked"
    stacked_neighbors = x.get_spatial_cache(stacked_key)
    if stacked_neighbors is None:
        offsets = tuple(offset for offset, _ in neighbors)
        indices = torch.stack([indices for _, indices in neighbors]).to(features.device)
        stacked_neighbors = (offsets, indices)
        x.register_spatial_cache(stacked_key, stacked_neighbors)

    offsets, indices = stacked_neighbors
    weights = op.weight.permute(1, 2, 3, 4, 0).reshape(-1, features.shape[1], op.out_channels)
    chunk_size = 3
    for start in range(0, len(offsets), chunk_size):
        end = min(start + chunk_size, len(offsets))
        chunk_indices = indices[start:end]
        valid = chunk_indices >= 0
        gathered = features.index_select(0, chunk_indices.clamp_min(0).reshape(-1))
        gathered = gathered.reshape(end - start, features.shape[0], features.shape[1])
        gathered.mul_(valid.to(dtype=gathered.dtype).unsqueeze(-1))
        contribution = torch.bmm(gathered, weights[start:end]).sum(dim=0)
        output.add_(contribution)
        del gathered, contribution
    if op.bias is not None:
        output.add_(op.bias)
    return x.replace(output)


ZERO_ROWS = 384
STRIPES = "trellis2_ascend_stripes"


def striped_indices(plan):
    n = plan.shape[1]
    lanes = torch.arange(n, device=plan.device, dtype=torch.int32) % ZERO_ROWS
    return torch.where(plan > 0, plan - 1, lanes + n)


class Trellis2Decoder(Subdivisions):
    flat_attention = True
    heads = None

    def conv(self, op, x, f, out):
        if op.backend != "torch" or f.device.type != "npu" or not 0 < len(f) < 2**31 // 27:
            return None
        idx = x.get_spatial_cache(STRIPES)
        if idx is None:
            plan = x.get_spatial_cache(PLAN)
            if plan is None:
                if x._scale != (1, 1, 1):
                    return None
                neighbors = op.neighbor_map(x.coords, op.kernel_size, op.dilation)
                plan = torch.stack([v.to(device=f.device, dtype=torch.int32) for _, v in neighbors]) + 1
                x.register_spatial_cache(PLAN, plan)
            idx = striped_indices(plan)
            x.register_spatial_cache(STRIPES, idx)

        # Spread absent neighbors across zero rows without changing the topology.
        n, channels = f.shape
        padded = torch.cat((f, f.new_zeros(ZERO_ROWS, channels)))
        w = op.weight.permute(1, 2, 3, 4, 0).reshape(27, channels, op.out_channels)
        # Retain the Ascend backend's three-offset reduction order.
        for start in range(0, 27, 3):
            gathered = padded.index_select(0, idx[start : start + 3].flatten()).view(3, n, channels)
            out.add_(torch.bmm(gathered, w[start : start + 3]).sum(0))
            del gathered
        if op.bias is not None:
            out.add_(op.bias)
        return x.replace(out)
