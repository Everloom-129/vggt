# visualize wrist camera video from DROID robot into 3D scene
# sample frames cumulatively at intervals, and store the output GLB file as name_idx.glb
# for example, given ordered frames with FRAME_STEP=10
#   .../00001.jpg, 00002.jpg, ..., 00010.jpg, ..., 00020.jpg, ...
# the output GLB files should be
#   "wrist_video_0.glb" -> uses frame index [0]
#   "wrist_video_10.glb" -> uses frame indices [0, 10]
#   "wrist_video_20.glb" -> uses frame indices [0, 10, 20]

import os
import glob
import re
from typing import List, Optional

import sys
from datetime import datetime
from tqdm import tqdm

import imageio.v2 as imageio
import numpy as np
import torch
import trimesh

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map
from visual_util import predictions_to_glb

DEFAULT_DATA_ROOT = (
    # "/mnt/sda/edward/projects/aawr/data/online_data/complex/AAWR_0520/"
    # "success/{date}/{time_frame}/recordings/frames/hand_camera/*.jpg"

    # "/mnt/sda/edward/projects/aawr/data/offline_data/complex/data_hard_pineapple_clean/"
    # "success/{date}/{time_frame}/recordings/frames/hand_camera/*.jpg"
    "/mnt/sda/edward/projects/aawr/data/offline_data/shelf_cabinet/"
    "data_dual_pineapple_1030/success/{date}/{time_frame}/recordings/frames/hand_camera/*.jpg"
)


def build_glob_from_date_time(date: str, time_frame: str, template: str = DEFAULT_DATA_ROOT) -> str:
    return template.format(date=date, time_frame=time_frame)


# -------------------------
# Simple configuration area
# -------------------------
# Either set DIRECT_GLOB to a frames glob, or set DATE/TIME_FRAME.
DATE = "2025-10-30"
TIME_FRAME = f"{DATE}_19-57-53"

# Output and processing options
OUT_DIR: Optional[str] = None  # None -> auto next to frames folder
# OUT_DIR = "./results/wrist_video/"
PREFIX = "wrist_video"
MAX_FRAMES: Optional[int] = None
STEP = 1  # Initial sampling step when collecting images
FRAME_STEP = 10  # Step size for cumulative GLB export: [0], [0,10], [0,10,20], ...
CONF_THRES = 50.0
SHOW_CAM = True
MASK_BLACK_BG = False
MASK_WHITE_BG = False
PREDICTION_MODE = "Depthmap and Camera Branch"  # or "Pointmap Branch"
# If wrist camera is mounted upside-down, set to "roll_180"
ORIENTATION_FIX = "pitch_180"  # options: None, "roll_180", "pitch_180", "yaw_180", "xz_swap"
FPS = 2

# Fixed-camera controls for PNG rendering (applied to all frames)
# Offsets are scaled by scene diagonal length
CAMERA_WORLD_OFFSET = np.array([0.0, 0.0, 0.0])   # translate camera in world axes (x,y,z)
CAMERA_CAMERA_OFFSET = np.array([0.0, 0.00,  0.1])  # translate in camera axes (right, up, forward)
CAMERA_EULER_OFFSET_DEG = np.array([-15.0, 0.0, 0.0])  # rotations about camera X,Y,Z (deg)

def _natural_key(path: str):
    name = os.path.basename(path)
    # Split into digit and non-digit chunks: ['frame_', '12', '.jpg'] -> ['frame_', 12, '.jpg']
    parts = re.split(r"(\d+)", name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def collect_images(path_glob: str, max_frames: Optional[int] = None, step: int = 1) -> List[str]:
    image_paths = sorted(glob.glob(path_glob), key=_natural_key)
    if step > 1:
        image_paths = image_paths[::step]
    if max_frames is not None:
        image_paths = image_paths[:max_frames]
    return image_paths


def load_model(device: str) -> VGGT:
    print("Initializing and loading VGGT model...")
    model = VGGT()
    _URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
    model.load_state_dict(torch.hub.load_state_dict_from_url(_URL))
    model.eval()
    model = model.to(device)
    return model


def run_inference_on_images(model: VGGT, image_paths: List[str], device: str) -> dict:
    images = load_and_preprocess_images(image_paths).to(device)

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=(device == "cuda"), dtype=dtype):
            predictions = model(images)

    extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic

    # Convert tensors to numpy and remove batch dimension
    for key in list(predictions.keys()):
        if isinstance(predictions[key], torch.Tensor):
            predictions[key] = predictions[key].detach().cpu().numpy().squeeze(0)

    # Unproject depth to point map
    depth_map = predictions["depth"]  # (S, H, W, 1)
    world_points = unproject_depth_map_to_point_map(depth_map, predictions["extrinsic"], predictions["intrinsic"])
    predictions["world_points_from_depth"] = world_points

    # Ensure mandatory keys exist (fallback shapes if missing)
    if "world_points" not in predictions:
        predictions["world_points"] = world_points
        predictions["world_points_conf"] = predictions.get(
            "depth_conf", np.ones_like(world_points[..., 0], dtype=np.float32)
        )

    return predictions


def export_cumulative_glbs(
    image_paths: List[str],
    model: VGGT,
    out_dir: str,
    prefix: str = "wrist_video",
    device: str = "cuda",
    conf_thres: float = 50.0,
    show_cam: bool = True,
    mask_black_bg: bool = False,
    mask_white_bg: bool = False,
    prediction_mode: str = "Depthmap and Camera Branch",
    frame_step: int = 10,
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    total = len(image_paths)
    print(f"Found {total} frame(s). Exporting cumulative GLBs with step={frame_step} to: {out_dir}")
    
    # Build cumulative frame indices: [0], [0, 10], [0, 10, 20], ...
    frame_indices = list(range(0, total, frame_step))
    if frame_indices[-1] != total - 1:
        # Always include the last frame
        frame_indices.append(total - 1)
    
    num_exports = len(frame_indices)
    glb_paths: List[str] = []
    global_min = None
    global_max = None
    camera_fov = None
    camera_transform = None


    for idx, frame_idx in enumerate(tqdm(frame_indices, desc="Generating GLBs", unit="scene")):
        # Build cumulative subset: only include frames at indices [0, frame_step, 2*frame_step, ..., frame_idx]
        subset_indices = [i for i in frame_indices[:idx + 1]]
        subset = [image_paths[i] for i in subset_indices]
        # tqdm.write(f"[{idx+1}/{num_exports}] Running inference on frames {subset_indices} ({len(subset)} frame(s))...")
        preds = run_inference_on_images(model, subset, device)

        scene = predictions_to_glb(
            preds,
            conf_thres=conf_thres,
            filter_by_frames="All",
            mask_black_bg=mask_black_bg,
            mask_white_bg=mask_white_bg,
            show_cam=show_cam,
            mask_sky=False,
            target_dir=None,
            prediction_mode=prediction_mode,
            orientation_fix=ORIENTATION_FIX,
        )

        glb_path = os.path.join(out_dir, f"{prefix}_{frame_idx}.glb")
        scene.export(file_obj=glb_path)

        bounds = scene.bounds

        if global_min is None:
            global_min = bounds[0].copy()
            global_max = bounds[1].copy()
        else:
            global_min = np.minimum(global_min, bounds[0])
            global_max = np.maximum(global_max, bounds[1])

        camera_fov = scene.camera.fov.copy()
        camera_transform = scene.camera_transform.copy()

        glb_paths.append(glb_path)

        # tqdm.write(f"Saved GLB: {glb_path}")

        del preds
        if device == "cuda":
            torch.cuda.empty_cache()
    if not glb_paths:
        raise ValueError("No GLB generated")

    resolution = (1280, 720)

    # Build a single fixed camera transform (world->camera) and reuse for all frames
    base_camera = trimesh.scene.cameras.Camera(fov=camera_fov, resolution=resolution)
    base_world_to_cam = camera_transform

    # Convert to cam->world to apply intuitive offsets
    cam_to_world = np.linalg.inv(base_world_to_cam)

    # Scale offsets with scene size
    scene_diag = float(np.linalg.norm(global_max - global_min)) if (global_max is not None and global_min is not None) else 1.0
    world_offset = scene_diag * CAMERA_WORLD_OFFSET.astype(np.float64)
    camera_offset = scene_diag * CAMERA_CAMERA_OFFSET.astype(np.float64)

    # Apply position offsets (world, then camera-relative)
    cam_to_world[:3, 3] += world_offset
    cam_to_world[:3, 3] += cam_to_world[:3, :3] @ camera_offset

    # Apply camera-axis Euler rotation offsets (X,Y,Z in degrees)
    rx, ry, rz = np.deg2rad(CAMERA_EULER_OFFSET_DEG.astype(np.float64))
    R = np.eye(4)
    if rx != 0.0:
        R = R @ trimesh.transformations.rotation_matrix(rx, [1, 0, 0])
    if ry != 0.0:
        R = R @ trimesh.transformations.rotation_matrix(ry, [0, 1, 0])
    if rz != 0.0:
        R = R @ trimesh.transformations.rotation_matrix(rz, [0, 0, 1])
    cam_to_world = cam_to_world @ R

    fixed_world_to_cam = np.linalg.inv(cam_to_world)

    for glb_path in glb_paths:
        scene = trimesh.load(glb_path, force="scene")
        camera = trimesh.scene.cameras.Camera(fov=camera_fov, resolution=resolution)
        scene.camera = camera
        scene.camera_transform = fixed_world_to_cam

        # Add XYZ axes (R,G,B) at the origin to indicate world frame
        axis_len = float(np.linalg.norm(global_max - global_min)) * 0.1 if (global_max is not None and global_min is not None) else 0.1
        axis_len = max(axis_len, 1e-3)
        axis_rad = axis_len * 0.02

        def _add_axis(direction: str, color: tuple):
            cyl = trimesh.creation.cylinder(radius=axis_rad, height=axis_len, sections=16)
            if direction == "x":
                cyl.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 1, 0]))
                cyl.apply_translation([axis_len / 2.0, 0.0, 0.0])
            elif direction == "y":
                cyl.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1, 0, 0]))
                cyl.apply_translation([0.0, axis_len / 2.0, 0.0])
            else:  # "z"
                cyl.apply_translation([0.0, 0.0, axis_len / 2.0])
            cyl.visual.face_colors[:, :3] = color
            scene.add_geometry(cyl)

        _add_axis("x", (255, 0, 0))   # X - red
        _add_axis("y", (0, 255, 0))   # Y - green
        _add_axis("z", (0, 0, 255))   # Z - blue


        png = scene.save_image(resolution=resolution, visible=True)
        png_path = os.path.splitext(glb_path)[0] + ".png"
        with open(png_path, "wb") as f:
            f.write(png)

        print(f"Saved PNG: {png_path}")

def export_vggt_video(input_dir: str, out_dir: str, prefix: str = "wrist_vggt_video", fps: int = 1) -> None:
    png_paths = sorted(glob.glob(os.path.join(input_dir, "*.png")), key=_natural_key)
    print(f"Found {len(png_paths)} PNG files")
    video_path = os.path.join(out_dir, f"VGGT_{prefix}_{fps}fps.mp4")
    with imageio.get_writer(video_path, format="FFMPEG", fps=fps) as writer:
        for png_path in png_paths:
            image = imageio.imread(png_path)
            writer.append_data(image)

    print(f"Saved: {video_path} with {fps} FPS")

def run_vggt_single_episode(model, path_glob: str, full_traj_path: str):
    image_paths = collect_images(path_glob, max_frames=MAX_FRAMES, step=STEP)
    if len(image_paths) == 0:
        raise ValueError(f"No images found for glob: {path_glob}")
 
    folder = os.path.dirname(image_paths[0])
    glb_dir = os.path.join(full_traj_path, f"{PREFIX}_vggt")

    export_cumulative_glbs(
        image_paths=image_paths,
        model=model,
        out_dir=glb_dir,
        prefix=PREFIX,
        device=device,
        conf_thres=CONF_THRES,
        show_cam=SHOW_CAM,
        mask_black_bg=MASK_BLACK_BG,
        mask_white_bg=MASK_WHITE_BG,
        prediction_mode=PREDICTION_MODE,
        frame_step=FRAME_STEP,
    )

    export_vggt_video(input_dir=glb_dir, out_dir=full_traj_path, prefix=PREFIX, fps=FPS)

def test_loading(model):
    if not DATE or not TIME_FRAME:
        raise ValueError("Set DIRECT_GLOB or both DATE and TIME_FRAME in the config section.")
    # path_glob = build_glob_from_date_time(DATE, TIME_FRAME)
    path_glob = "/mnt/sda/edward/projects/aawr/demo_vids/pair1-longhorizon/success_teleoperation/recordings/frames/hand_camera/*.jpg"


    run_vggt_single_episode(model, path_glob, "results/")

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = load_model(device)

    # test_loading(model)
    DATA_DIRS = [ "presentation"] 
    # take in command line argument as TRAJ_ROOT
    TRAJ_ROOT = "/mnt/sda/edward/projects/aawr/demo_vids/" # sys.argv[1]

    for data_dir in DATA_DIRS:
        # traverse the subfolders in traj_dir/data_dirVGGT: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        for traj_dir_date in os.listdir(os.path.join(TRAJ_ROOT, data_dir)):
            if os.path.isdir(os.path.join(TRAJ_ROOT, data_dir, traj_dir_date)):
                for sub_traj_dir in os.listdir(os.path.join(TRAJ_ROOT, data_dir, traj_dir_date)):
                    full_traj_path = os.path.join(TRAJ_ROOT, data_dir, traj_dir_date, sub_traj_dir)
                    if os.path.isdir(full_traj_path):
                        if os.path.exists(os.path.join(full_traj_path, "vggt_done.md")):
                            continue
                        if not os.path.exists(os.path.join(full_traj_path, "trajectory.npz")):
                            print(f"No trajectory.npz found for {full_traj_path}")
                            continue
                        path_glob = os.path.join(full_traj_path, "recordings/frames/hand_camera/*.jpg")

                        print("=running vggt for single episode=")
                        run_vggt_single_episode(model, path_glob, full_traj_path)

                        with open(os.path.join(full_traj_path, "vggt_done.md"), "w") as f:
                            f.write(f"VGGT: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                            f.write(f"FPS: {FPS}, ORIENTATION_FIX: {ORIENTATION_FIX}")