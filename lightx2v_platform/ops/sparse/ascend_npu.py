import torch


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
