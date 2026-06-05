#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate Swin-6D-style pose visualizations for LMO.

The script overlays projected 3D bounding boxes from predicted and ground-truth
poses on the original RGB images. It intentionally avoids project-heavy
dependencies such as cv2/mmcv so it can be used as a lightweight figure tool.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import struct
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw


# Some saved prediction files contain torch.Tensor scores. On Windows, loading
# them together with numpy/PIL may initialize multiple OpenMP runtimes.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


LMO_ID2OBJ = {
    1: "ape",
    5: "can",
    6: "cat",
    8: "driller",
    9: "duck",
    10: "eggbox",
    11: "glue",
    12: "holepuncher",
}
LMO_OBJ2ID = {v: k for k, v in LMO_ID2OBJ.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pred-pkl",
        required=True,
        help="Path to *_preds.pkl produced by gdrn_custom_evaluator.py.",
    )
    parser.add_argument(
        "--dataset-root",
        default="datasets/BOP_DATASETS/lmo",
        help="Path to the LMO BOP dataset root.",
    )
    parser.add_argument(
        "--out-dir",
        default="output/vis_lmo_swin_style",
        help="Directory for individual visualizations and montage.",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=12,
        help="Maximum number of individual images to save.",
    )
    parser.add_argument(
        "--objects",
        default="ape,can,cat,driller,duck,eggbox,glue,holepuncher",
        help="Comma-separated object names to visualize.",
    )
    parser.add_argument(
        "--max-per-object",
        type=int,
        default=2,
        help="Maximum number of examples selected per object.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed used when selecting examples.",
    )
    parser.add_argument(
        "--draw-points",
        action="store_true",
        help="Also project sampled model vertices using the predicted pose.",
    )
    parser.add_argument(
        "--point-count",
        type=int,
        default=2000,
        help="Number of model vertices to draw when --draw-points is enabled.",
    )
    parser.add_argument(
        "--draw-axis",
        action="store_true",
        help="Draw predicted object coordinate axes at the projected object origin.",
    )
    parser.add_argument(
        "--grid-cols",
        type=int,
        default=3,
        help="Number of columns in the saved montage image.",
    )
    parser.add_argument(
        "--line-width",
        type=int,
        default=3,
        help="Line width for projected 3D boxes.",
    )
    return parser.parse_args()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_preds(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def to_numpy(x) -> np.ndarray:
    """Convert numpy arrays, tensors, and lists to numpy arrays."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def bbox_corners_from_model_info(info: Dict[str, float]) -> np.ndarray:
    """Return 8 bbox corners in meters from BOP models_info values in mm."""
    min_x, min_y, min_z = info["min_x"], info["min_y"], info["min_z"]
    max_x = min_x + info["size_x"]
    max_y = min_y + info["size_y"]
    max_z = min_z + info["size_z"]
    corners_mm = np.array(
        [
            [min_x, min_y, min_z],
            [max_x, min_y, min_z],
            [max_x, max_y, min_z],
            [min_x, max_y, min_z],
            [min_x, min_y, max_z],
            [max_x, min_y, max_z],
            [max_x, max_y, max_z],
            [min_x, max_y, max_z],
        ],
        dtype=np.float32,
    )
    return corners_mm / 1000.0


def project_points(points: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project 3D model points in meters to image pixels."""
    cam = (R @ points.T) + t.reshape(3, 1)
    proj = K @ cam
    uv = (proj[:2, :] / np.clip(proj[2:3, :], 1e-8, None)).T
    return uv, cam[2, :]


def draw_projected_box(
    draw: ImageDraw.ImageDraw,
    uv: np.ndarray,
    color: Tuple[int, int, int],
    width: int,
) -> None:
    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]
    pts = [(float(x), float(y)) for x, y in uv]
    for i, j in edges:
        draw.line([pts[i], pts[j]], fill=color, width=width)


def draw_axis(
    draw: ImageDraw.ImageDraw,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    axis_len: float,
    width: int,
) -> None:
    axes = np.array(
        [
            [0.0, 0.0, 0.0],
            [axis_len, 0.0, 0.0],
            [0.0, axis_len, 0.0],
            [0.0, 0.0, axis_len],
        ],
        dtype=np.float32,
    )
    uv, z = project_points(axes, R, t, K)
    if np.any(z <= 0):
        return
    o = tuple(uv[0].tolist())
    draw.line([o, tuple(uv[1].tolist())], fill=(255, 0, 0), width=width)
    draw.line([o, tuple(uv[2].tolist())], fill=(0, 200, 0), width=width)
    draw.line([o, tuple(uv[3].tolist())], fill=(0, 80, 255), width=width)


def read_ply_vertices_xyz(path: Path) -> np.ndarray:
    """Read xyz vertices from simple BOP binary_little_endian/ascii PLY files."""
    with path.open("rb") as f:
        header_lines = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Invalid PLY header: {path}")
            header_lines.append(line.decode("ascii", errors="ignore").strip())
            if header_lines[-1] == "end_header":
                break

        fmt = next(line for line in header_lines if line.startswith("format ")).split()[1]
        vertex_count = 0
        vertex_props = []
        in_vertex = False
        for line in header_lines:
            parts = line.split()
            if len(parts) >= 3 and parts[:2] == ["element", "vertex"]:
                vertex_count = int(parts[2])
                in_vertex = True
                continue
            if len(parts) >= 3 and parts[:2] == ["element", "face"]:
                in_vertex = False
            if in_vertex and len(parts) >= 3 and parts[0] == "property":
                vertex_props.append(parts[1])

        if fmt == "binary_little_endian":
            dtype_map = {"float": "<f4", "float32": "<f4", "double": "<f8"}
            if any(prop not in dtype_map for prop in vertex_props):
                raise ValueError(f"Unsupported vertex property types in {path}: {vertex_props}")
            dtype = np.dtype([(f"p{i}", dtype_map[prop]) for i, prop in enumerate(vertex_props)])
            data = np.fromfile(f, dtype=dtype, count=vertex_count)
            pts = np.stack([data["p0"], data["p1"], data["p2"]], axis=1).astype(np.float32)
            return pts / 1000.0

        if fmt == "ascii":
            rows = []
            for _ in range(vertex_count):
                rows.append([float(v) for v in f.readline().decode("ascii").split()[:3]])
            return np.asarray(rows, dtype=np.float32) / 1000.0

    raise ValueError(f"Unsupported PLY format {fmt} in {path}")


def draw_projected_points(
    draw: ImageDraw.ImageDraw,
    points: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
    count: int,
    color: Tuple[int, int, int],
    image_size: Tuple[int, int],
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    if len(points) > count:
        points = points[rng.choice(len(points), size=count, replace=False)]
    uv, z = project_points(points, R, t, K)
    w, h = image_size
    for (x, y), zz in zip(uv, z):
        if zz <= 0 or x < 0 or y < 0 or x >= w or y >= h:
            continue
        draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=color)


def find_gt_pose_for_object(scene_gt: Dict[str, list], im_id: int, obj_id: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    for gt in scene_gt[str(im_id)]:
        if int(gt["obj_id"]) == int(obj_id):
            R = np.asarray(gt["cam_R_m2c"], dtype=np.float32).reshape(3, 3)
            t = np.asarray(gt["cam_t_m2c"], dtype=np.float32) / 1000.0
            return R, t
    return None


def parse_file_name(file_name: str) -> Tuple[int, int]:
    # Example: datasets/BOP_DATASETS/lmo/test/000002/rgb/000000.png
    path = Path(file_name.replace("\\", "/"))
    im_id = int(path.stem)
    scene_id = int(path.parents[1].name)
    return scene_id, im_id


def select_examples(preds, object_names: List[str], max_per_object: int, num_images: int, seed: int):
    rng = random.Random(seed)
    selected = []
    for obj_name in object_names:
        if obj_name not in preds:
            continue
        items = list(preds[obj_name].items())
        rng.shuffle(items)
        for file_name, pred in items[:max_per_object]:
            selected.append((obj_name, file_name, pred))
    rng.shuffle(selected)
    return selected[:num_images]


def make_montage(image_paths: Iterable[Path], out_path: Path, cols: int) -> None:
    images = [Image.open(path).convert("RGB") for path in image_paths]
    if not images:
        return
    tile_w, tile_h = images[0].size
    rows = int(math.ceil(len(images) / float(cols)))
    canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), (255, 255, 255))
    for idx, img in enumerate(images):
        r, c = divmod(idx, cols)
        canvas.paste(img, (c * tile_w, r * tile_h))
    canvas.save(out_path)


def main() -> None:
    args = parse_args()
    pred_path = Path(args.pred_pkl)
    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    preds = load_preds(pred_path)
    scene_root = dataset_root / "test" / "000002"
    scene_gt = load_json(scene_root / "scene_gt.json")
    scene_camera = load_json(scene_root / "scene_camera.json")
    model_info = load_json(dataset_root / "models_eval" / "models_info.json")

    object_names = [name.strip() for name in args.objects.split(",") if name.strip()]
    examples = select_examples(preds, object_names, args.max_per_object, args.num_images, args.seed)

    ply_cache: Dict[int, np.ndarray] = {}
    saved = []
    for idx, (obj_name, file_name, pred) in enumerate(examples):
        obj_id = LMO_OBJ2ID[obj_name]
        scene_id, im_id = parse_file_name(file_name)
        if scene_id != 2:
            continue
        gt_pose = find_gt_pose_for_object(scene_gt, im_id, obj_id)
        if gt_pose is None:
            continue

        image_path = Path(file_name)
        if not image_path.is_absolute():
            image_path = Path.cwd() / image_path
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)

        K = np.asarray(scene_camera[str(im_id)]["cam_K"], dtype=np.float32).reshape(3, 3)
        bbox3d = bbox_corners_from_model_info(model_info[str(obj_id)])

        R_gt, t_gt = gt_pose
        R_pred = to_numpy(pred["R"]).astype(np.float32)
        t_pred = to_numpy(pred["t"]).astype(np.float32).reshape(3)

        uv_gt, _ = project_points(bbox3d, R_gt, t_gt, K)
        uv_pred, _ = project_points(bbox3d, R_pred, t_pred, K)

        if args.draw_points:
            if obj_id not in ply_cache:
                ply_cache[obj_id] = read_ply_vertices_xyz(dataset_root / "models_eval" / f"obj_{obj_id:06d}.ply")
            draw_projected_points(
                draw,
                ply_cache[obj_id],
                R_pred,
                t_pred,
                K,
                args.point_count,
                color=(0, 255, 0),
                image_size=image.size,
                seed=args.seed + idx,
            )

        # Swin-6D caption: green = predicted pose, blue = ground truth pose.
        draw_projected_box(draw, uv_gt, color=(0, 80, 255), width=args.line_width)
        draw_projected_box(draw, uv_pred, color=(0, 220, 0), width=args.line_width)

        if args.draw_axis:
            axis_len = float(max(bbox3d.max(axis=0) - bbox3d.min(axis=0))) * 0.65
            draw_axis(draw, K, R_pred, t_pred, axis_len=axis_len, width=args.line_width)

        out_name = f"{idx:02d}_{obj_name}_{im_id:06d}.png"
        out_path = out_dir / out_name
        image.save(out_path)
        saved.append(out_path)

    montage_path = out_dir / "montage.png"
    make_montage(saved, montage_path, cols=args.grid_cols)

    print(f"Saved {len(saved)} visualizations to: {out_dir}")
    if saved:
        print(f"Saved montage to: {montage_path}")


if __name__ == "__main__":
    main()
