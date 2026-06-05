#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Visualize LMO pose predictions with RDPN6D/SIXD utility functions.

This script is intentionally thin: it only reads *_preds.pkl and BOP-LMO
annotations, while 3D point projection and 3D box drawing are delegated to
lib.pysixd.misc.points_to_2D and lib.pysixd.misc.draw_projected_box3d.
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

import cv2
import numpy as np

from lib.pysixd import inout, misc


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
    parser.add_argument("--pred-pkl", required=True, help="Path to an RDPN6D/GDRN *_preds.pkl file.")
    parser.add_argument("--dataset-root", default="datasets/BOP_DATASETS/lmo", help="LMO BOP dataset root.")
    parser.add_argument("--out-dir", default="output/vis_lmo_rdpn_utils", help="Output directory.")
    parser.add_argument("--objects", default="ape,can,cat,driller,duck,eggbox,glue,holepuncher")
    parser.add_argument("--num-images", type=int, default=12)
    parser.add_argument("--max-per-object", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--line-width", type=int, default=3)
    parser.add_argument("--grid-cols", type=int, default=3)
    parser.add_argument(
        "--sort-by-center-error",
        action="store_true",
        help="Prefer examples where projected prediction and GT centers are close.",
    )
    parser.add_argument(
        "--max-center-error",
        type=float,
        default=None,
        help="Only save examples whose projected translation center error is below this pixel threshold.",
    )
    parser.add_argument("--draw-pred-axis", action="store_true", help="Draw predicted coordinate axes.")
    return parser.parse_args()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_preds(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def parse_file_name(file_name: str) -> Tuple[int, int]:
    # Example: datasets/BOP_DATASETS/lmo/test/000002/rgb/000000.png
    path = Path(file_name.replace("\\", "/"))
    return int(path.parents[1].name), int(path.stem)


def find_gt_pose(scene_gt: Dict[str, list], im_id: int, obj_id: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    for gt in scene_gt[str(im_id)]:
        if int(gt["obj_id"]) == int(obj_id):
            R = np.asarray(gt["cam_R_m2c"], dtype=np.float32).reshape(3, 3)
            t = np.asarray(gt["cam_t_m2c"], dtype=np.float32) / 1000.0
            return R, t
    return None


def projected_center(K: np.ndarray, t: np.ndarray) -> np.ndarray:
    p = K.dot(t.reshape(3))
    return p[:2] / p[2]


def get_axis_points(points_3d: np.ndarray, scale: float = 0.65) -> np.ndarray:
    min_xyz = points_3d.min(axis=0)
    max_xyz = points_3d.max(axis=0)
    center = (min_xyz + max_xyz) * 0.5
    axis_len = float(np.max(max_xyz - min_xyz)) * scale
    return np.asarray(
        [
            center,
            center + np.array([axis_len, 0.0, 0.0], dtype=np.float32),
            center + np.array([0.0, axis_len, 0.0], dtype=np.float32),
            center + np.array([0.0, 0.0, axis_len], dtype=np.float32),
        ],
        dtype=np.float32,
    )


def draw_axis_bgr(img: np.ndarray, axis_2d: np.ndarray, width: int) -> np.ndarray:
    axis_2d = axis_2d.astype(np.int32)
    o = tuple(axis_2d[0])
    cv2.line(img, o, tuple(axis_2d[1]), (0, 0, 255), width, cv2.LINE_AA)
    cv2.line(img, o, tuple(axis_2d[2]), (0, 200, 0), width, cv2.LINE_AA)
    cv2.line(img, o, tuple(axis_2d[3]), (255, 80, 0), width, cv2.LINE_AA)
    return img


def make_montage(image_paths: Iterable[Path], out_path: Path, cols: int) -> None:
    imgs = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in image_paths]
    imgs = [im for im in imgs if im is not None]
    if not imgs:
        return
    h, w = imgs[0].shape[:2]
    rows = int(math.ceil(len(imgs) / float(cols)))
    canvas = np.full((rows * h, cols * w, 3), 255, dtype=np.uint8)
    for idx, im in enumerate(imgs):
        r, c = divmod(idx, cols)
        canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = im
    cv2.imwrite(str(out_path), canvas)


def collect_examples(args, preds, scene_gt, scene_camera):
    rng = random.Random(args.seed)
    object_names = [name.strip() for name in args.objects.split(",") if name.strip()]
    examples = []
    for obj_name in object_names:
        if obj_name not in preds:
            continue
        obj_id = LMO_OBJ2ID[obj_name]
        items = list(preds[obj_name].items())
        rng.shuffle(items)
        for file_name, pred in items[: args.max_per_object]:
            scene_id, im_id = parse_file_name(file_name)
            if scene_id != 2:
                continue
            gt_pose = find_gt_pose(scene_gt, im_id, obj_id)
            if gt_pose is None:
                continue
            K = np.asarray(scene_camera[str(im_id)]["cam_K"], dtype=np.float32).reshape(3, 3)
            R_gt, t_gt = gt_pose
            R_pred = to_numpy(pred["R"]).astype(np.float32)
            t_pred = to_numpy(pred["t"]).astype(np.float32).reshape(3)
            center_error = float(np.linalg.norm(projected_center(K, t_pred) - projected_center(K, t_gt)))
            trans_error = float(np.linalg.norm(t_pred - t_gt))
            if args.max_center_error is not None and center_error > args.max_center_error:
                continue
            examples.append(
                {
                    "obj_name": obj_name,
                    "obj_id": obj_id,
                    "file_name": file_name,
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
        examples.sort(key=lambda x: x["center_error"])
    else:
        rng.shuffle(examples)
    return examples[: args.num_images]


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    preds = load_preds(Path(args.pred_pkl))
    scene_root = dataset_root / "test" / "000002"
    scene_gt = load_json(scene_root / "scene_gt.json")
    scene_camera = load_json(scene_root / "scene_camera.json")

    examples = collect_examples(args, preds, scene_gt, scene_camera)
    model_cache: Dict[int, np.ndarray] = {}
    saved: List[Path] = []
    report_rows = []

    for idx, ex in enumerate(examples):
        obj_id = ex["obj_id"]
        if obj_id not in model_cache:
            ply_path = dataset_root / "models_eval" / f"obj_{obj_id:06d}.ply"
            model_cache[obj_id] = inout.load_ply_model(str(ply_path), vertex_scale=0.001).astype(np.float32)
        points_3d = model_cache[obj_id]
        corners_3d = misc.get_3D_corners(points_3d).astype(np.float32)

        image_path = Path(ex["file_name"])
        if not image_path.is_absolute():
            image_path = Path.cwd() / image_path
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is None:
            continue

        gt_2d, _ = misc.points_to_2D(corners_3d, ex["R_gt"], ex["t_gt"], ex["K"])
        pred_2d, _ = misc.points_to_2D(corners_3d, ex["R_pred"], ex["t_pred"], ex["K"])

        # RDPN/Swin-style color convention used here: green = prediction, blue = GT.
        img = misc.draw_projected_box3d(img, gt_2d, color=(255, 0, 0), middle_color=(255, 0, 0), bottom_color=(255, 0, 0), thickness=args.line_width)
        img = misc.draw_projected_box3d(img, pred_2d, color=(0, 255, 0), middle_color=(0, 255, 0), bottom_color=(0, 255, 0), thickness=args.line_width)

        if args.draw_pred_axis:
            axis_3d = get_axis_points(points_3d)
            axis_2d, _ = misc.points_to_2D(axis_3d, ex["R_pred"], ex["t_pred"], ex["K"])
            img = draw_axis_bgr(img, axis_2d, args.line_width)

        out_path = out_dir / f"{idx:02d}_{ex['obj_name']}_{ex['im_id']:06d}_ce{ex['center_error']:.1f}.png"
        cv2.imwrite(str(out_path), img)
        saved.append(out_path)
        report_rows.append(
            {
                "image": out_path.name,
                "object": ex["obj_name"],
                "im_id": ex["im_id"],
                "center_error_px": f"{ex['center_error']:.3f}",
                "translation_error_m": f"{ex['trans_error']:.6f}",
                "file_name": ex["file_name"],
            }
        )

    montage_path = out_dir / "montage.png"
    make_montage(saved, montage_path, args.grid_cols)

    with (out_dir / "selection_report.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image", "object", "im_id", "center_error_px", "translation_error_m", "file_name"],
        )
        writer.writeheader()
        writer.writerows(report_rows)

    print(f"Saved {len(saved)} images to: {out_dir}")
    if saved:
        print(f"Saved montage to: {montage_path}")
        print(f"Saved selection report to: {out_dir / 'selection_report.csv'}")


if __name__ == "__main__":
    main()
