import numpy as np
import trimesh

# Load GLB
scene = trimesh.load("model.glb")

# If it’s a Scene (multiple meshes or hierarchy)
if isinstance(scene, trimesh.Scene):
    print("=== Scene Summary ===")
    print("Number of geometries:", len(scene.geometry))
    print("Bounds:\n", scene.bounds)
    print("Scale (diag length):", np.ptp(scene.bounds[1] - scene.bounds[0]))
    print("Camera rays:", scene.camera_rays)
    print("\n=== Geometry List ===")
    for name, geom in scene.geometry.items():
        print(f"  {name}: {type(geom)}, verts={len(geom.vertices)}")

    print("\n=== Scene Graph Nodes ===")
    for node_name in scene.graph.nodes_geometry:
        tf, geom_name = scene.graph[node_name]
        print(f"Node: {node_name}, Geometry: {geom_name}")
        print("Transform:\n", tf)
        print("-" * 40)

else:
    print("=== Single Mesh Summary ===")
    print("Vertices:", len(scene.vertices))
    print("Faces:", len(scene.faces))
    print("Bounds:\n", scene.bounds)
    print("Center of mass:", scene.center_mass)
