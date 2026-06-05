#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate Swin-6D-style 6D pose visualizations for BOP LM/LMO results.

The script reads RDPN6D/GDRN *_preds.pkl files and overlays projected 3D
bounding boxes from predicted and ground-truth poses on RGB images.

Color convention:
    green: predicted pose
    blue: ground-truth pose
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from PIL import Image, ImageDraw


ID2OBJ = {
    "lm": {
        1: "ape",
        2: "benchvise",
        3: "bowl",
        4: "camera",
        5: "can",
        6: "cat",
        7: "cup",
        8: "driller",
        9: "duck",
        10: "eggbox",
        11: "glue",
        12: "holepuncher",
        13: "iron",
        14: "lamp",
        15: "phone",
    },
    "lmo": {
        1: "ape",
        5: "can",
        6: "cat",
        8: "driller",
        9: "duck",
        10: "eggbox",
        11: "glue",
        12: "holepuncher",
    },
    "ycbv": {
        1: "master_chef_can",
        2: "cracker_box",
        3: "sugar_box",
        4: "tomato_soup_can",
        5: "mustard_bottle",
        6: "tuna_fish_can",
        7: "pudding_box",
        8: "gelatin_box",
        9: "potted_meat_can",
        10: "banana",
        11: "pitcher_base",
        12: "bleach_cleanser",
        13: "bowl",
        14: "mug",
        15: "power_drill",
        16: "wood_block",
        17: "scissors",
        18: "large_marker",
        19: "large_clamp",
        20: "extra_large_clamp",
        21: "foam_brick",
    },
}
OBJ2ID = {dataset: {v: k for k, v in obj_map.items()} for dataset, obj_map in ID2OBJ.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--pred-pkl", help="Path to an RDPN6D/GDRN *_preds.pkl file.")
    input_group.add_argument("--pred-csv", help="Path to a BOP-format result CSV file.")
    parser.add_argument("--dataset", choices=["lm", "lmo", "ycbv"], required=True, help="BOP dataset name.")
    parser.add_argument("--dataset-root", default=None, help="Dataset root; defaults to datasets/BOP_DATASETS/<dataset>.")
    parser.add_argument("--out-dir", required=True, help="Directory for individual visualizations and montage.")
    parser.add_argument("--objects", default="", help="Comma-separated object names. Empty means all objects in pkl.")
    parser.add_argument("--num-images", type=int, default=40, help="Maximum number of images saved in total.")
    parser.add_argument("--max-per-object", type=int, default=4, help="Maximum selected images per object.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--line-width", type=int, default=3)
    parser.add_argument("--grid-cols", type=int, default=4)
    parser.add_argument("--sort-by-center-error", action="store_true", help="Prefer visually well-aligned examples.")
    parser.add_argument("--max-center-error", type=float, default=None, help="Optional projected-center error filter in pixels.")
    parser.add_argument("--draw-axis", action="store_true", help="Draw predicted object coordinate axes.")
    return parser.parse_args()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_preds(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def load_csv_preds(path: Path, dataset: str) -> Dict[str, Dict[str, dict]]:
    """Load BOP CSV predictions as the same object->image structure as pkl.

    CSV translations are stored in millimeters by the evaluator, so they are
    converted to meters to match the internal RDPN6D/GDRN prediction convention.
    """
    preds: Dict[str, Dict[str, dict]] = {}
    dataset_root = Path("datasets") / "BOP_DATASETS" / dataset
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            obj_id = int(row["obj_id"])
            obj_name = ID2OBJ[dataset].get(obj_id)
            if obj_name is None:
                continue
            scene_id = int(row["scene_id"])
            im_id = int(row["im_id"])
            R = np.asarray([float(v) for v in row["R"].split()], dtype=np.float32).reshape(3, 3)
            t = np.asarray([float(v) for v in row["t"].split()], dtype=np.float32) / 1000.0
            file_name = str(dataset_root / "test" / f"{scene_id:06d}" / "rgb" / f"{im_id:06d}.png")
            preds.setdefault(obj_name, {})[file_name] = {
                "score": float(row.get("score", 1.0)),
                "R": R,
                "t": t,
                "time": float(row.get("time", -1.0)),
            }
    return preds


def to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def bbox_corners_from_model_info(info: Dict[str, float]) -> np.ndarray:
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
    cam = (R @ points.T) + t.reshape(3, 1)
    proj = K @ cam
    uv = (proj[:2, :] / np.clip(proj[2:3, :], 1e-8, None)).T
    return uv, cam[2, :]


def project_center(K: np.ndarray, t: np.ndarray) -> np.ndarray:
    p = K @ t.reshape(3)
    return p[:2] / np.clip(p[2], 1e-8, None)


def draw_projected_box(draw: ImageDraw.ImageDraw, uv: np.ndarray, color: Tuple[int, int, int], width: int) -> None:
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


def draw_axis(draw: ImageDraw.ImageDraw, K: np.ndarray, R: np.ndarray, t: np.ndarray, corners: np.ndarray, width: int) -> None:
    center = (corners.min(axis=0) + corners.max(axis=0)) * 0.5
    axis_len = float(np.max(corners.max(axis=0) - corners.min(axis=0))) * 0.65
    axes = np.asarray(
        [
            center,
            center + np.array([axis_len, 0.0, 0.0], dtype=np.float32),
            center + np.array([0.0, axis_len, 0.0], dtype=np.float32),
            center + np.array([0.0, 0.0, axis_len], dtype=np.float32),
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


def parse_file_name(file_name: str) -> Tuple[int, int]:
    path = Path(file_name.replace("\\", "/"))
    return int(path.parents[1].name), int(path.stem)


def find_gt_pose(scene_gt: Dict[str, list], im_id: int, obj_id: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    for gt in scene_gt[str(im_id)]:
        if int(gt["obj_id"]) == int(obj_id):
            R = np.asarray(gt["cam_R_m2c"], dtype=np.float32).reshape(3, 3)
            t = np.asarray(gt["cam_t_m2c"], dtype=np.float32) / 1000.0
            return R, t
    return None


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


def collect_examples(args, preds, dataset_root: Path, scene_cache: Dict[int, tuple]) -> List[dict]:
    rng = random.Random(args.seed)
    wanted = [name.strip() for name in args.objects.split(",") if name.strip()] or list(preds.keys())
    selected: List[dict] = []
    for obj_name in wanted:
        if obj_name not in preds or obj_name not in OBJ2ID[args.dataset]:
            continue
        obj_id = OBJ2ID[args.dataset][obj_name]
        per_object = []
        for file_name, pred in preds[obj_name].items():
            scene_id, im_id = parse_file_name(file_name)
            if scene_id not in scene_cache:
                scene_dir = dataset_root / "test" / f"{scene_id:06d}"
                scene_cache[scene_id] = (
                    load_json(scene_dir / "scene_gt.json"),
                    load_json(scene_dir / "scene_camera.json"),
                )
            scene_gt, scene_camera = scene_cache[scene_id]
            gt_pose = find_gt_pose(scene_gt, im_id, obj_id)
            if gt_pose is None:
                continue
            K = np.asarray(scene_camera[str(im_id)]["cam_K"], dtype=np.float32).reshape(3, 3)
            R_gt, t_gt = gt_pose
            R_pred = to_numpy(pred["R"]).astype(np.float32)
            t_pred = to_numpy(pred["t"]).astype(np.float32).reshape(3)
            center_error = float(np.linalg.norm(project_center(K, t_pred) - project_center(K, t_gt)))
            trans_error = float(np.linalg.norm(t_pred - t_gt))
            if args.max_center_error is not None and center_error > args.max_center_error:
                continue
            per_object.append(
                {
                    "obj_name": obj_name,
                    "obj_id": obj_id,
                    "file_name": file_name,
                    "scene_id": scene_id,
                    "im_id": im_id,
                    "K": K,
                    "R_gt": R_gt,
                    "t_gt": t_gt,
                    "R_pred": R_pred,
                    "t_pred": t_pred,
                    "center_error": center_error,
                    "trans_error": trans_error,
                }
            )
        if args.sort_by_center_error:
            per_object.sort(key=lambda item: item["center_error"])
        else:
            rng.shuffle(per_object)
        selected.extend(per_object[: args.max_per_object])

    if args.sort_by_center_error:
        selected.sort(key=lambda item: (item["obj_name"], item["center_error"]))
    else:
        rng.shuffle(selected)
    return selected[: args.num_images]


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root or f"datasets/BOP_DATASETS/{args.dataset}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.pred_pkl:
        preds = load_preds(Path(args.pred_pkl))
    else:
        preds = load_csv_preds(Path(args.pred_csv), args.dataset)
    model_info = load_json(dataset_root / "models_eval" / "models_info.json")
    scene_cache: Dict[int, tuple] = {}
    examples = collect_examples(args, preds, dataset_root, scene_cache)

    saved: List[Path] = []
    report_rows: List[dict] = []
    for idx, ex in enumerate(examples):
        image_path = Path(ex["file_name"])
        if not image_path.is_absolute():
            image_path = Path.cwd() / image_path
        if not image_path.exists():
            continue
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)

        corners = bbox_corners_from_model_info(model_info[str(ex["obj_id"])])
        uv_gt, _ = project_points(corners, ex["R_gt"], ex["t_gt"], ex["K"])
        uv_pred, _ = project_points(corners, ex["R_pred"], ex["t_pred"], ex["K"])

        draw_projected_box(draw, uv_gt, color=(0, 80, 255), width=args.line_width)
        draw_projected_box(draw, uv_pred, color=(0, 220, 0), width=args.line_width)
        if args.draw_axis:
            draw_axis(draw, ex["K"], ex["R_pred"], ex["t_pred"], corners, width=args.line_width)

        out_name = (
            f"{idx:03d}_{ex['obj_name']}_s{ex['scene_id']:06d}_i{ex['im_id']:06d}"
            f"_ce{ex['center_error']:.1f}.png"
        )
        out_path = out_dir / out_name
        image.save(out_path)
        saved.append(out_path)
        report_rows.append(
            {
                "image": out_path.name,
                "object": ex["obj_name"],
                "scene_id": ex["scene_id"],
                "im_id": ex["im_id"],
                "center_error_px": f"{ex['center_error']:.3f}",
                "translation_error_m": f"{ex['trans_error']:.6f}",
                "file_name": ex["file_name"],
            }
        )

    make_montage(saved, out_dir / "montage.png", cols=args.grid_cols)
    with (out_dir / "selection_report.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image", "object", "scene_id", "im_id", "center_error_px", "translation_error_m", "file_name"],
        )
        writer.writeheader()
        writer.writerows(report_rows)

    print(f"Saved {len(saved)} visualizations to: {out_dir}")
    if saved:
        print(f"Saved montage to: {out_dir / 'montage.png'}")
        print(f"Saved selection report to: {out_dir / 'selection_report.csv'}")


if __name__ == "__main__":
    main()
