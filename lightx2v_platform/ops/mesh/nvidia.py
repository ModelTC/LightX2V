def fill_mesh_holes(vertices, faces, max_hole_perimeter=3e-2):
    import cumesh

    device = vertices.device
    mesh = cumesh.CuMesh()
    mesh.init(vertices.float().cuda(), faces.int().cuda())
    mesh.get_edges()
    mesh.get_boundary_info()
    if mesh.num_boundaries == 0:
        return vertices, faces
    mesh.get_vertex_edge_adjacency()
    mesh.get_vertex_boundary_adjacency()
    mesh.get_manifold_boundary_adjacency()
    mesh.read_manifold_boundary_adjacency()
    mesh.get_boundary_connected_components()
    mesh.get_boundary_loops()
    if mesh.num_boundary_loops == 0:
        return vertices, faces
    mesh.fill_holes(max_hole_perimeter=max_hole_perimeter)
    vertices, faces = mesh.read()
    return vertices.to(device), faces.to(device)


def export_textured_mesh(result, path, **settings):
    from o_voxel.postprocess import to_glb

    layout = dict(base_color=slice(0, 3), metallic=slice(3, 4), roughness=slice(4, 5), alpha=slice(5, 6))
    scene = to_glb(
        vertices=result["vertices"],
        faces=result["faces"],
        attr_volume=result["texture_attrs"].cuda(),
        coords=result["texture_coords"][:, 1:].cuda(),
        attr_layout=layout,
        voxel_size=1 / int(result["resolution"]),
        aabb=[[-0.5] * 3, [0.5] * 3],
        **settings,
    )
    scene.export(str(path), extension_webp=True)
