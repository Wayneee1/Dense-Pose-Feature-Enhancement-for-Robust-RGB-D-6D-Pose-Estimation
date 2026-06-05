import os
import sys
import numpy as np
import torch
import cv2
import mmcv
import time
from PIL import Image

# Setup paths
cur_dir = os.getcwd()
sys.path.insert(0, cur_dir)

from core.gdrn_modeling.data_loader_onthefly import depth_to_xyz
# We need to import the original loading logic to compare. 
# Since we can't easily import the *old* method because we shadowed the file in the new loader,
# we will implement the old logic here manually (it's simple pickle loading).

def get_xyz_original(xyz_path, im_H, im_W):
    """
    Simulate the original dataloader logic.
    """
    xyz_info = mmcv.load(xyz_path)
    x1, y1, x2, y2 = xyz_info["xyxy"]
    xyz_crop = xyz_info["xyz_crop"]
    xyz = np.zeros((im_H, im_W, 3), dtype=np.float32)
    xyz[y1 : y2 + 1, x1 : x2 + 1, :] = xyz_crop
    return xyz

def get_xyz_new(depth_path, K, im_H, im_W, depth_scale=1000.0):
    """
    Use the new on-the-fly logic.
    """
    depth_pil = Image.open(depth_path)
    if depth_pil.size != (im_W, im_H):
        depth_pil = depth_pil.resize((im_W, im_H), resample=Image.NEAREST)
    
    depth_img = np.array(depth_pil).astype(np.float32)
    depth_img = depth_img / depth_scale
    
    xyz = depth_to_xyz(depth_img, K)
    return xyz

def verify_dataset_sample(dataset_root, sample_idx=0):
    """
    This is a template function. 
    You need to point it to a valid sample in your dataset.
    """
    print("============================================")
    print("Starting Consistency & Performance Check...")
    print("============================================")

    # ---------------------------------------------------------
    # TODO: PLEASE SET THESE PATHS TO A REAL SAMPLE IN YOUR DATASET
    # ---------------------------------------------------------
    # Example paths (Modify these!)
    # Based on user feedback: path should be D:\CV\RDPN6D-main\datasets\BOP_DATASETS\lm\test\000001
    # or if lmo is present: D:\CV\RDPN6D-main\datasets\BOP_DATASETS\lmo\test\000002
    
    # Let's try to detect valid path automatically
    candidates = [
        os.path.join(dataset_root, "lmo/test/000002"),
        os.path.join(dataset_root, "lm/test/000001"),
        # Fallback to absolute paths if dataset_root is relative
        "/mnt/d/CV/RDPN6D-main/datasets/BOP_DATASETS/lmo/test/000002",
        "/mnt/d/CV/RDPN6D-main/datasets/BOP_DATASETS/lm/test/000001",
    ]
    
    base_path = None
    for p in candidates:
        if os.path.exists(p):
            base_path = p
            print(f"[INFO] Found valid dataset path: {base_path}")
            break
            
    if base_path is None:
        print("[ERROR] Could not find any valid dataset path in candidates.")
        print(f"Searched: {candidates}")
        return

    depth_path = os.path.join(base_path, "depth/000000.png")
    xyz_path = os.path.join(base_path, "xyz_crop/000000.pkl") 
    
    # Check if we are running on Windows
    if os.name == 'nt':
        # Hardcode Windows path as fallback
        base_path = r"D:\CV\RDPN6D-main\datasets\BOP_DATASETS\lm\test\000001"
        if os.path.exists(r"D:\CV\RDPN6D-main\datasets\BOP_DATASETS\lmo\test\000002"):
             base_path = r"D:\CV\RDPN6D-main\datasets\BOP_DATASETS\lmo\test\000002"
             
        depth_path = os.path.join(base_path, "depth", "000000.png")
        xyz_path = os.path.join(base_path, "xyz_crop", "000000.pkl")
    # ---------------------------------------------------------
    K = np.array([[572.4114, 0.0, 325.2611],
                  [0.0, 573.57043, 242.04899],
                  [0.0, 0.0, 1.0]], dtype=np.float32)
    im_H, im_W = 480, 640
    # ---------------------------------------------------------

    if not os.path.exists(depth_path):
        print(f"[ERROR] Depth file not found: {depth_path}")
        print("Please edit 'tools/verify_xyz_consistency.py' and set valid paths.")
        return

    # 1. Performance Benchmark
    print("\n[Benchmark] Running 100 iterations...")
    
    # New Method
    t0 = time.time()
    for _ in range(100):
        _ = get_xyz_new(depth_path, K, im_H, im_W)
    t_new = (time.time() - t0) / 100.0 * 1000
    print(f"New (On-the-fly): {t_new:.2f} ms/frame")

    # Old Method (only if file exists)
    if os.path.exists(xyz_path):
        t0 = time.time()
        for _ in range(100):
            _ = get_xyz_original(xyz_path, im_H, im_W)
        t_old = (time.time() - t0) / 100.0 * 1000
        print(f"Old (Pickle Load): {t_old:.2f} ms/frame")
        
        # 2. Consistency Check
        print("\n[Consistency] Checking value differences...")
        xyz_old = get_xyz_original(xyz_path, im_H, im_W)
        xyz_new = get_xyz_new(depth_path, K, im_H, im_W)
        
        # Compare only where depth > 0 (valid regions)
        mask = xyz_old[:,:,2] > 0
        diff = np.abs(xyz_old[mask] - xyz_new[mask])
        
        print(f"Max Difference: {diff.max():.6f} meters")
        print(f"Mean Difference: {diff.mean():.6f} meters")
        
        if diff.max() < 1e-3: # 1mm tolerance
            print(">> PASSED: Differences are negligible (< 1mm).")
        else:
            print(">> WARNING: Differences exceed 1mm. Check depth scale or intrinsics.")
    else:
        print(f"\n[Warning] XYZ pickle file not found at {xyz_path}. Skipping consistency check.")
        print("Only performance benchmark for New Method was run.")

if __name__ == "__main__":
    # Assuming standard structure
    dataset_root = "datasets/BOP_DATASETS" 
    # Try to make dataset_root absolute if running from project root
    if not os.path.exists(dataset_root):
         # Try absolute path for WSL
         dataset_root = "/mnt/d/CV/RDPN6D-main/datasets/BOP_DATASETS"
         
    verify_dataset_sample(dataset_root)
