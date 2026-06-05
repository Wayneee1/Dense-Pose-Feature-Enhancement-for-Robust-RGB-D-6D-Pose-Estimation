#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Visualize BOP LM/LMO poses with RDPN6D's built-in visualization utilities.

This server-oriented script uses:
    lib.pysixd.misc.points_to_2D
    lib.pysixd.misc.draw_projected_box3d

It supports RDPN6D/GDRN *_preds.pkl files and BOP-format CSV files.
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
    parser.add_argument("--dataset", choices=["lm", "lmo", "ycbv"], required=True)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--objects", default="", help="Comma-separated object names. Empty means all objects in results.")
    parser.add_argument("--num-images", type=int, default=40)
    parser.add_argument("--max-per-object", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--line-width", type=int, default=3)
    parser.add_argument("--grid-cols", type=int, default=4)
    parser.add_argument("--sort-by-center-error", action="store_true")
    parser.add_argument("--max-center-error", type=float, default=None)
    return parser.parse_args()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_pkl(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def load_csv_preds(path: Path, dataset: str) -> Dict[str, Dict[str, dict]]:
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


def project_center(K: np.ndarray, t: np.ndarray) -> np.ndarray:
    p = K.dot(t.reshape(3))
    return p[:2] / np.clip(p[2], 1e-8, None)


def make_montage(image_paths: Iterable[Path], out_path: Path, cols: int) -> None:
    images = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in image_paths]
    images = [im for im in images if im is not None]
    if not images:
        return
    h, w = images[0].shape[:2]
    rows = int(math.ceil(len(images) / float(cols)))
    canvas = np.full((rows * h, cols * w, 3), 255, dtype=np.uint8)
    for idx, img in enumerate(images):
        r, c = divmod(idx, cols)
        canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = img
    cv2.imwrite(str(out_path), canvas)


def collect_examples(args, preds, dataset_root: Path, scene_cache: Dict[int, tuple]) -> List[dict]:
    rng = random.Random(args.seed)
    wanted = [name.strip() for name in args.objects.split(",") if name.strip()] or list(preds.keys())
    examples: List[dict] = []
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
                    "translation_error": float(np.linalg.norm(t_pred - t_gt)),
                }
            )
        if args.sort_by_center_error:
            per_object.sort(key=lambda x: x["center_error"])
        else:
            rng.shuffle(per_object)
        examples.extend(per_object[: args.max_per_object])
    if args.sort_by_center_error:
        examples.sort(key=lambda x: (x["obj_name"], x["center_error"]))
    else:
        rng.shuffle(examples)
    return examples[: args.num_images]


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root or f"datasets/BOP_DATASETS/{args.dataset}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    preds = load_pkl(Path(args.pred_pkl)) if args.pred_pkl else load_csv_preds(Path(args.pred_csv), args.dataset)
    examples = collect_examples(args, preds, dataset_root, scene_cache={})

    model_cache: Dict[int, np.ndarray] = {}
    saved: List[Path] = []
    report_rows: List[dict] = []
    for idx, ex in enumerate(examples):
        obj_id = ex["obj_id"]
        if obj_id not in model_cache:
            ply_path = dataset_root / "models_eval" / f"obj_{obj_id:06d}.ply"
            model_cache[obj_id] = inout.load_ply_model(str(ply_path), vertex_scale=0.001).astype(np.float32)
        corners_3d = misc.get_3D_corners(model_cache[obj_id]).astype(np.float32)

        image_path = Path(ex["file_name"])
        if not image_path.is_absolute():
            image_path = Path.cwd() / image_path
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is None:
            continue

        gt_2d, _ = misc.points_to_2D(corners_3d, ex["R_gt"], ex["t_gt"], ex["K"])
        pred_2d, _ = misc.points_to_2D(corners_3d, ex["R_pred"], ex["t_pred"], ex["K"])

        # OpenCV uses BGR. Blue = GT, green = prediction.
        img = misc.draw_projected_box3d(
            img,
            gt_2d,
            color=(255, 0, 0),
            middle_color=(255, 0, 0),
            bottom_color=(255, 0, 0),
            thickness=args.line_width,
        )
        img = misc.draw_projected_box3d(
            img,
            pred_2d,
            color=(0, 255, 0),
            middle_color=(0, 255, 0),
            bottom_color=(0, 255, 0),
            thickness=args.line_width,
        )

        out_path = out_dir / (
            f"{idx:03d}_{ex['obj_name']}_s{ex['scene_id']:06d}_i{ex['im_id']:06d}"
            f"_ce{ex['center_error']:.1f}.png"
        )
        cv2.imwrite(str(out_path), img)
        saved.append(out_path)
        report_rows.append(
            {
                "image": out_path.name,
                "object": ex["obj_name"],
                "scene_id": ex["scene_id"],
                "im_id": ex["im_id"],
                "center_error_px": f"{ex['center_error']:.3f}",
                "translation_error_m": f"{ex['translation_error']:.6f}",
                "file_name": ex["file_name"],
            }
        )

    make_montage(saved, out_dir / "montage.png", args.grid_cols)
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
