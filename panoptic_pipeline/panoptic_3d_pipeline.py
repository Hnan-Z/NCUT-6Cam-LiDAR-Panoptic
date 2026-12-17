"""
6-Camera Synchronous YOLO + 3D Occlusion-Aware Panoptic Segmentation Pipeline.

Produces SemanticKITTI-compatible 6-camera 3D panoptic datasets:
  - 6-camera full 360-deg LiDAR projection & exposure-balanced RGB mapping
  - Synchronous 6-camera YOLOv11-seg GPU instance segmentation
  - Occlusion-aware Z-buffer 3D mask lifting + 3D DBSCAN denoising
  - Cross-camera 3D instance fusion (unified global 3D instance IDs across overlaps)
  - Geometric Stuff classification (floor, ceiling, wall, desk/cabinet)
  - Standard SemanticKITTI binary .bin + uint32 .label + calib.txt + 3D PLY/JSON outputs
"""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial import cKDTree

from calib_utils import (
    DEFAULT_CAM_ORDER,
    balance_exposure,
    imread_unicode,
    imwrite_unicode,
    load_verified_6cam_calib,
    project_lidar_to_cam,
    save_calib_files,
    zbuffer_visibility_mask,
)
from panoptic_ontology import (
    CLASS_PRIORITY,
    COCO_TO_SEMANTIC_ID,
    SEMANTIC_CLASSES,
    encode_panoptic_labels,
    get_instance_rgb,
    write_semantickitti_yaml,
)


DEFAULT_YOLO_CANDIDATES = [
    r"D:\pycharm-project\lidar-segmentation-rebuild\segmentation\yolo11l-seg.pt",
    r"D:\pycharm-project\lidar_pano_yolov8_3d\yolo11l-seg.pt",
    r"D:\Project-New\yolo11n-seg.pt",
]


def find_default_yolo_weights() -> str:
    for p in DEFAULT_YOLO_CANDIDATES:
        if os.path.isfile(p):
            return p
    return "yolo11l-seg.pt"


def load_lidar_points(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load LiDAR points from .csv, .ply, or .bin -> returns (xyz float64 [N,3], intensity float32 [N])."""
    suf = path.suffix.lower()
    if suf == ".csv":
        df = pd.read_csv(path)
        xyz = df[["x", "y", "z"]].to_numpy(dtype=np.float64)
        if "intensity" in df.columns:
            inten = df["intensity"].to_numpy(dtype=np.float32)
        else:
            inten = np.full(len(xyz), 50.0, dtype=np.float32)
    elif suf == ".bin":
        arr = np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)
        xyz = arr[:, :3].astype(np.float64)
        inten = arr[:, 3].astype(np.float32)
    elif suf == ".ply":
        pcd = o3d.io.read_point_cloud(str(path))
        xyz = np.asarray(pcd.points, dtype=np.float64)
        inten = np.full(len(xyz), 50.0, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported LiDAR format: {path}")

    valid = np.isfinite(xyz).all(axis=1)
    return xyz[valid], inten[valid]


def discover_dataset_frames(
    dataset_dir: Path,
    cam_serials: List[str],
    min_lidar_pts: int = 15000,
) -> List[dict]:
    """
    Auto-detect dataset layout and return list of synchronized frames:
      [{ 'frame_id': str, 'lidar_path': Path, 'images': {serial: Path} }, ...]
    Supports:
      1) synced_20260327_165014: lidar/frame_*.csv + cameras/MV-CB060-10GC-S(<SN>)/frame_*.jpg
      2) Acquisition app: lidar/*.ply + CAM/<Slot>_<SN>/*.jpg
      3) KITTI-6Cam: velodyne/*.bin + image_0..5/*.jpg
    """
    frames: List[dict] = []

    # Layout 1: lidar/*.csv + cameras/MV-CB060-10GC-S(<SN>)/*.jpg
    if (dataset_dir / "lidar").is_dir() and (dataset_dir / "cameras").is_dir():
        lidar_files = sorted((dataset_dir / "lidar").glob("*.csv"))
        cam_dirs = {}
        for sub in (dataset_dir / "cameras").iterdir():
            if sub.is_dir():
                for sn in cam_serials:
                    if sn in sub.name:
                        cam_dirs[sn] = sub
        for lf in lidar_files:
            stem = lf.stem
            # Quick check for partial wrap frames in synced_20260327
            if lf.stat().st_size < 400_000 and min_lidar_pts > 5000:
                continue
            imgs = {}
            ok = True
            for sn in cam_serials:
                if sn not in cam_dirs:
                    ok = False
                    break
                cand = cam_dirs[sn] / f"{stem}.jpg"
                if not cand.exists():
                    cand = cam_dirs[sn] / f"{stem}.png"
                if not cand.exists():
                    ok = False
                    break
                imgs[sn] = cand
            if ok:
                frames.append({"frame_id": stem, "lidar_path": lf, "images": imgs})
        return frames

    # Layout 2: Acquisition app (lidar/*.ply + CAM/*_<SN>/*.jpg)
    if (dataset_dir / "lidar").is_dir() and (dataset_dir / "CAM").is_dir():
        lidar_files = sorted((dataset_dir / "lidar").glob("*.ply"))
        cam_dirs = {}
        for sub in (dataset_dir / "CAM").iterdir():
            if sub.is_dir():
                for sn in cam_serials:
                    if sn in sub.name:
                        cam_dirs[sn] = sub
        for lf in lidar_files:
            stem = lf.stem
            imgs = {}
            ok = True
            for sn in cam_serials:
                if sn not in cam_dirs:
                    ok = False
                    break
                cand = cam_dirs[sn] / f"{stem}.jpg"
                if not cand.exists():
                    ok = False
                    break
                imgs[sn] = cand
            if ok:
                frames.append({"frame_id": stem, "lidar_path": lf, "images": imgs})
        return frames

    # Layout 3: KITTI-6Cam (velodyne/*.bin + image_0..5/*.jpg, reading meta.json for serial->image_i mapping!)
    if (dataset_dir / "velodyne").is_dir() and (dataset_dir / "image_0").is_dir():
        slot_by_serial: Dict[str, int] = {}
        meta_p = dataset_dir / "meta.json"
        if meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if isinstance(meta.get("cameras"), dict):
                for k, v in meta["cameras"].items():
                    idx = int(k.split("_")[1])
                    sn = str(v).split("(")[-1].rstrip(")")
                    slot_by_serial[sn] = idx
        lidar_files = sorted((dataset_dir / "velodyne").glob("*.bin"))
        for lf in lidar_files:
            stem = lf.stem
            imgs = {}
            ok = True
            for idx, sn in enumerate(cam_serials):
                img_slot = slot_by_serial.get(sn, idx)
                cand = dataset_dir / f"image_{img_slot}" / f"{stem}.jpg"
                if not cand.exists():
                    cand = dataset_dir / f"image_{img_slot}" / f"{stem}.png"
                if not cand.exists():
                    ok = False
                    break
                imgs[sn] = cand
            if ok:
                frames.append({"frame_id": stem, "lidar_path": lf, "images": imgs})
        return frames

    raise RuntimeError(f"Unrecognized 6-camera dataset layout in: {dataset_dir}")


def build_global_fused_cloud(
    frames: List[dict],
    r_min: float = 0.35,
    r_max: float = 9.0,
    voxel_size: float = 0.015,
    max_fuse_frames: int = 30,
    center_idx: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fuse static full-rotation 360-deg scans around center_idx into a crisp dense global point cloud.
    """
    if len(frames) > max_fuse_frames:
        c = (len(frames) // 2) if center_idx is None else center_idx
        half = max_fuse_frames // 2
        lo = max(0, min(c - half, len(frames) - max_fuse_frames))
        use_frames = frames[lo : lo + max_fuse_frames]
    else:
        use_frames = frames

    pts_all, inten_all = [], []
    for fr in use_frames:
        xyz, inten = load_lidar_points(fr["lidar_path"])
        r = np.linalg.norm(xyz, axis=1)
        m = (r >= r_min) & (r <= r_max)
        pts_all.append(xyz[m])
        inten_all.append(inten[m])

    xyz_cat = np.vstack(pts_all)
    inten_cat = np.concatenate(inten_all)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz_cat)
    # Encode intensity in grayscale color to preserve average intensity across voxelization
    i_norm = np.clip(inten_cat / 255.0, 0.0, 1.0)
    pcd.colors = o3d.utility.Vector3dVector(np.column_stack([i_norm, i_norm, i_norm]))
    pcd = pcd.voxel_down_sample(voxel_size)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=16, std_ratio=2.4)

    xyz_out = np.asarray(pcd.points, dtype=np.float64)
    inten_out = (np.asarray(pcd.colors)[:, 0] * 255.0).astype(np.float32)
    return xyz_out, inten_out


def project_all_cameras_and_color(
    xyz: np.ndarray,
    cams: Dict[str, dict],
    imgs_bgr: Dict[str, np.ndarray],
    z_min: float = 0.30,
    z_max: float = 60.0,
    zbuf_grid_div: int = 6,
    zbuf_abs_margin: float = 0.20,
) -> Tuple[Dict[str, dict], np.ndarray, np.ndarray]:
    """
    Project global 3D point cloud into all 6 cameras with Z-buffer occlusion filtering,
    and map 6-camera exposure-balanced RGB onto every visible 3D point (choosing the camera
    closest to the optical axis in overlap regions).

    Returns:
      cam_projs: {serial: {'idx', 'u', 'v', 'z', 'vis'}}
      rgb_mapped: (N, 3) uint8 RGB
      best_cam_slot: (N,) int8 (-1 if outside all cameras' vertical FOV)
    """
    N = len(xyz)
    rgb_mapped = np.full((N, 3), 48, dtype=np.uint8)
    best_cam_slot = np.full(N, -1, dtype=np.int8)
    best_score = np.full(N, np.inf, dtype=np.float32)

    cam_projs: Dict[str, dict] = {}
    for cam, info in cams.items():
        W, H = info["width"], info["height"]
        idx, u, v, z = project_lidar_to_cam(xyz, info, z_min=z_min, z_max=z_max)
        vis = zbuffer_visibility_mask(
            u, v, z, W, H,
            grid_div=zbuf_grid_div,
            kernel_size=3,
            abs_margin=zbuf_abs_margin,
            rel_margin=0.055,
        )
        cam_projs[cam] = {"idx": idx, "u": u, "v": v, "z": z, "vis": vis}

        if not np.any(vis):
            continue
        iv = idx[vis]
        uv_x = u[vis]
        uv_y = v[vis]

        # Normalized radial distance from optical center (smaller = better quality / less edge distortion)
        dx = (uv_x - info["K"][0, 2]) / (0.5 * W)
        dy = (uv_y - info["K"][1, 2]) / (0.5 * H)
        radial_score = np.sqrt(dx * dx + dy * dy).astype(np.float32)

        better = radial_score < best_score[iv]
        if np.any(better):
            upd_pts = iv[better]
            best_score[upd_pts] = radial_score[better]
            best_cam_slot[upd_pts] = info["slot_id"]

            im_bgr = imgs_bgr[cam]
            px = np.clip(np.round(uv_x[better]).astype(np.int32), 0, W - 1)
            py = np.clip(np.round(uv_y[better]).astype(np.int32), 0, H - 1)
            bgr_vals = im_bgr[py, px]
            rgb_mapped[upd_pts] = bgr_vals[:, ::-1]

    return cam_projs, rgb_mapped, best_cam_slot


def run_6cam_yolo_segmentation(
    model,
    imgs_bgr: Dict[str, np.ndarray],
    cam_order: List[str],
    imgsz: int = 1280,
    conf: float = 0.25,
    iou: float = 0.50,
    device: str = "cuda:0",
) -> Dict[str, List[dict]]:
    """
    Run synchronous batched YOLOv11-seg inference on all 6 camera images simultaneously.
    Returns {serial: [ {det_idx, coco_id, sem_id, class_name, conf, bbox_xyxy, mask_bool} ]}.
    """
    batch = [imgs_bgr[c] for c in cam_order]
    results = model.predict(
        source=batch,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        retina_masks=True,
        device=device,
        verbose=False,
    )

    all_dets: Dict[str, List[dict]] = {}
    for cam, res in zip(cam_order, results):
        H, W = imgs_bgr[cam].shape[:2]
        dets: List[dict] = []
        if res.boxes is not None and res.masks is not None and len(res.boxes) > 0:
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            confs = res.boxes.conf.cpu().numpy().astype(float)
            masks_data = res.masks.data.cpu().numpy()

            for i in range(len(cls_ids)):
                coco_id = int(cls_ids[i])
                if coco_id not in COCO_TO_SEMANTIC_ID:
                    continue
                sem_id = COCO_TO_SEMANTIC_ID[coco_id]
                c_val = float(confs[i])
                x1, y1, x2, y2 = boxes_xyxy[i]

                # Filter tiny bottom-edge ego/operator slivers right next to the tripod
                if sem_id == 30 and y2 > 0.95 * H and y1 > 0.72 * H:
                    continue

                # Filter low-confidence huge flat dining-table masks that cover whole floor/desk walls
                area_ratio = ((x2 - x1) * (y2 - y1)) / float(W * H)
                if sem_id == 65 and area_ratio > 0.35 and c_val < 0.55:
                    continue

                m_raw = masks_data[i]
                if m_raw.shape[0] != H or m_raw.shape[1] != W:
                    m_full = cv2.resize(m_raw, (W, H), interpolation=cv2.INTER_LINEAR) > 0.5
                else:
                    m_full = m_raw > 0.5

                if int(m_full.sum()) < 400:
                    continue

                dets.append(
                    {
                        "cam": cam,
                        "det_idx": len(dets),
                        "coco_id": coco_id,
                        "sem_id": sem_id,
                        "class_name": SEMANTIC_CLASSES[sem_id]["name"],
                        "conf": c_val,
                        "bbox": [float(x1), float(y1), float(x2), float(y2)],
                        "mask": m_full,
                    }
                )
        all_dets[cam] = dets
    return all_dets


def lift_2d_instances_to_3d_and_fuse(
    xyz: np.ndarray,
    cam_projs: Dict[str, dict],
    dets_6cam: Dict[str, List[dict]],
    cams: Dict[str, dict],
    min_pts_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, List[dict], Dict[Tuple[str, int], int]]:
    """
    Core 3D Panoptic Lifting & Cross-Camera 3D Instance Fusion:
      1. For each 2D instance mask in every camera, collect Z-buffer-visible 3D points
         inside the eroded core mask.
      2. Run 3D DBSCAN clustering to extract the coherent foreground 3D object cluster
         and reject any background wall/edge bleed.
      3. Expand inside the full 2D mask within the cluster's 3D bounding box + depth band
         so the complete crisp 3D object silhouette is captured.
      4. Fuse cross-camera 3D instance candidates of the same semantic class when they
         overlap in 3D space across adjacent cameras' 60-deg seams -> unified global IDs!
      5. Resolve any multi-class 3D point conflicts by foreground priority + depth.

    Returns:
      thing_sem_ids:  (N,) int32 (0 if not assigned to any thing instance)
      thing_inst_ids: (N,) int32 (0 if stuff, 1..M for global 3D instances)
      instances_meta: list of global 3D instance dicts (with 3D bbox, cameras, etc.)
      det_to_global:  {(cam, det_idx): global_instance_id}
    """
    N = len(xyz)
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    # Step 1 & 2: Lift per-camera 2D masks -> clean 3D foreground candidates
    candidates: List[dict] = []
    for cam, dets in dets_6cam.items():
        proj = cam_projs[cam]
        vis = proj["vis"]
        if not np.any(vis):
            continue
        p_idx = proj["idx"][vis]
        p_u = np.round(proj["u"][vis]).astype(np.int32)
        p_v = np.round(proj["v"][vis]).astype(np.int32)
        p_z = proj["z"][vis]
        W, H = cams[cam]["width"], cams[cam]["height"]
        p_u = np.clip(p_u, 0, W - 1)
        p_v = np.clip(p_v, 0, H - 1)

        for det in dets:
            sem_id = det["sem_id"]
            cls_cfg = SEMANTIC_CLASSES[sem_id]
            eps = float(cls_cfg.get("eps", 0.18))
            min_pts = max(8, int(round(cls_cfg.get("min_pts", 20) * min_pts_scale)))
            max_ext = float(cls_cfg.get("max_ext", 2.5))

            # Pinhole-perspective scale consistency lower bound:
            # prevents small distant background 2D masks (e.g., cars 15-25m behind a fence)
            # from hijacking foreground iron-fence or front-car 3D points!
            x1, y1, x2, y2 = det["bbox"]
            w_px = max(1.0, x2 - x1)
            h_px = max(1.0, y2 - y1)
            fx_cam = float(cams[cam]["K"][0, 0])
            z_min_phys = 0.0
            if sem_id == 10:  # car
                z_min_phys = 0.52 * fx_cam * 1.45 / max(h_px, 0.52 * w_px)
            elif sem_id in (18, 20):  # truck / bus
                z_min_phys = 0.52 * fx_cam * 2.10 / max(h_px, 0.52 * w_px)
            elif sem_id == 30:  # person
                z_min_phys = 0.42 * fx_cam * 1.45 / h_px

            mask_u8 = det["mask"].astype(np.uint8)
            core_mask = cv2.erode(mask_u8, erode_kernel) > 0

            in_core = core_mask[p_v, p_u]
            in_full = det["mask"][p_v, p_u]

            # Filter out physically impossible foreground occluders (e.g. fence in front of far car)
            if z_min_phys > 0.0:
                in_core = in_core & (p_z >= z_min_phys)
                in_full = in_full & (p_z >= z_min_phys)

            sel = in_core if int(in_core.sum()) >= min_pts else in_full
            if int(sel.sum()) < min_pts:
                continue

            cand_pt_ids = p_idx[sel]
            cand_xyz = xyz[cand_pt_ids]
            cand_z = p_z[sel]

            # 3D DBSCAN to separate the true foreground object from background wall rays
            sub_pcd = o3d.geometry.PointCloud()
            sub_pcd.points = o3d.utility.Vector3dVector(cand_xyz)
            labels = np.asarray(
                sub_pcd.cluster_dbscan(
                    eps=eps,
                    min_points=max(5, min(12, min_pts // 2)),
                    print_progress=False,
                )
            )
            uniq = [lb for lb in np.unique(labels) if lb >= 0]
            if not uniq:
                continue

            z_p25 = float(np.percentile(cand_z, 25))
            best_lb = None
            best_score = -1.0
            for lb in uniq:
                m_lb = labels == lb
                cnt = int(m_lb.sum())
                if cnt < min_pts:
                    continue
                pts_lb = cand_xyz[m_lb]
                ext = np.percentile(pts_lb, 98, axis=0) - np.percentile(pts_lb, 2, axis=0)
                if float(np.max(ext)) > max_ext * 1.35:
                    continue
                med_z = float(np.median(cand_z[m_lb]))
                # Prefer dominant foreground cluster close to front depth quantile
                depth_penalty = 1.0 + max(0.0, (med_z - z_p25) * 1.8)
                score = float(cnt) / depth_penalty
                if score > best_score:
                    best_score = score
                    best_lb = lb

            if best_lb is None:
                continue

            core_m = labels == best_lb
            core_xyz = cand_xyz[core_m]
            core_z = cand_z[core_m]

            # Expand back to full un-eroded 2D mask within coherent 3D envelope + depth band
            b_min = np.percentile(core_xyz, 1, axis=0) - eps * 1.1
            b_max = np.percentile(core_xyz, 99, axis=0) + eps * 1.1
            z_lo = float(np.percentile(core_z, 2)) - 0.14
            z_hi = float(np.percentile(core_z, 98)) + 0.16

            full_ids = p_idx[in_full]
            full_xyz = xyz[full_ids]
            full_z = p_z[in_full]
            in_env = (
                (full_xyz[:, 0] >= b_min[0]) & (full_xyz[:, 0] <= b_max[0])
                & (full_xyz[:, 1] >= b_min[1]) & (full_xyz[:, 1] <= b_max[1])
                & (full_xyz[:, 2] >= b_min[2]) & (full_xyz[:, 2] <= b_max[2])
                & (full_z >= z_lo) & (full_z <= z_hi)
            )
            final_ids = full_ids[in_env]
            if len(final_ids) < min_pts:
                final_ids = cand_pt_ids[core_m]

            final_xyz = xyz[final_ids]
            lo_q = np.percentile(final_xyz, 2, axis=0)
            hi_q = np.percentile(final_xyz, 98, axis=0)
            # Reject tiny ceiling exit signs misclassified as monitor_tv (high Z near ceiling)
            if sem_id == 61 and float(np.median(final_xyz[:, 2])) > 0.35 and float(np.max(hi_q - lo_q)) < 0.70:
                continue

            candidates.append(
                {
                    "cand_idx": len(candidates),
                    "cam": cam,
                    "det_idx": det["det_idx"],
                    "sem_id": sem_id,
                    "class_name": det["class_name"],
                    "conf": det["conf"],
                    "pt_ids": np.unique(final_ids),
                    "pt_set": set(final_ids.tolist()),
                    "bmin": lo_q,
                    "bmax": hi_q,
                    "med_z": float(np.median(core_z)),
                    "tree": cKDTree(final_xyz),
                }
            )

    # Step 3: Cross-Camera 3D Instance Fusion with Must-Not-Link Same-Camera Constraint
    # (Two distinct non-overlapping detections in the same camera represent different physical objects
    #  and must NEVER be transitively merged through an adjacent camera!)
    M_c = len(candidates)
    parent = list(range(M_c))
    group_cams: Dict[int, set] = {i: {candidates[i]["cam"]} for i in range(M_c)}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def can_union(a: int, b: int, allow_same_cam: bool = False) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        if not allow_same_cam and (group_cams[ra] & group_cams[rb]):
            return False
        return True

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
            group_cams[ra] |= group_cams[rb]

    # Collect candidate pairs sorted by strongest 3D overlap first (greedy best-first fusion)
    merge_edges = []
    for i in range(M_c):
        ci = candidates[i]
        for j in range(i + 1, M_c):
            cj = candidates[j]
            if ci["sem_id"] != cj["sem_id"]:
                continue
            if ci["cam"] == cj["cam"]:
                inter = len(ci["pt_set"].intersection(cj["pt_set"]))
                denom = max(1, min(len(ci["pt_set"]), len(cj["pt_set"])))
                ratio = inter / denom
                if ratio >= 0.55:
                    merge_edges.append((2.0 + ratio, i, j, True))
                continue

            # Different cameras: require genuine 3D point overlap or very tight surface proximity
            pad = 0.12
            bbox_overlap = np.all(ci["bmin"] - pad <= cj["bmax"]) and np.all(cj["bmin"] - pad <= ci["bmax"])
            if not bbox_overlap:
                continue

            inter = len(ci["pt_set"].intersection(cj["pt_set"]))
            min_sz = max(1, min(len(ci["pt_set"]), len(cj["pt_set"])))
            overlap_ratio = inter / min_sz

            # Centroid distance sanity check (prevents merging two distinct objects side-by-side)
            c_dist = float(np.linalg.norm(0.5 * (ci["bmin"] + ci["bmax"]) - 0.5 * (cj["bmin"] + cj["bmax"])))
            if ci["sem_id"] in (10, 18, 20):
                max_c_dist = 2.6  # vehicles can be 3-5m long across adjacent cameras!
                surf_thr = 0.35
            elif ci["sem_id"] == 30:
                max_c_dist = 0.55
                surf_thr = 0.14
            else:
                max_c_dist = 0.70
                surf_thr = 0.16
            if c_dist > max_c_dist and overlap_ratio < 0.25:
                continue

            if inter >= 12 and overlap_ratio >= 0.06:
                merge_edges.append((1.0 + overlap_ratio, i, j, False))
                continue

            small, big = (ci, cj) if len(ci["pt_ids"]) <= len(cj["pt_ids"]) else (cj, ci)
            dists, _ = big["tree"].query(xyz[small["pt_ids"]], k=1, distance_upper_bound=surf_thr)
            close_ratio = float(np.mean(np.isfinite(dists)))
            if close_ratio >= 0.22 and c_dist <= max_c_dist:
                merge_edges.append((close_ratio, i, j, False))

    merge_edges.sort(key=lambda x: x[0], reverse=True)
    for _, i, j, allow_same in merge_edges:
        if can_union(i, j, allow_same_cam=allow_same):
            union(i, j)

    groups: Dict[int, List[dict]] = defaultdict(list)
    for i, c in enumerate(candidates):
        groups[find(i)].append(c)

    # Sort fused global instances deterministically by (sem_id, azimuth)
    fused_list = []
    for _, grp in groups.items():
        all_ids = np.unique(np.concatenate([g["pt_ids"] for g in grp]))
        pts = xyz[all_ids]
        center = np.median(pts, axis=0)
        az = float(np.rad2deg(np.arctan2(center[1], center[0])))
        sem_id = grp[0]["sem_id"]
        mean_conf = float(np.mean([g["conf"] for g in grp]))
        min_med_z = float(np.min([g["med_z"] for g in grp]))
        fused_list.append(
            {
                "sem_id": sem_id,
                "class_name": SEMANTIC_CLASSES[sem_id]["name"],
                "azimuth_deg": az,
                "mean_conf": mean_conf,
                "min_med_z": min_med_z,
                "priority": CLASS_PRIORITY.get(sem_id, 50),
                "pt_ids": all_ids,
                "members": grp,
            }
        )

    fused_list.sort(key=lambda x: (x["sem_id"], x["azimuth_deg"]))

    # Step 4: Assign points to winning global instances (resolve class/overlap priority cleanly)
    thing_sem_ids = np.zeros(N, dtype=np.int32)
    thing_inst_ids = np.zeros(N, dtype=np.int32)
    pt_best_score = np.full(N, -1e9, dtype=np.float64)

    det_to_global: Dict[Tuple[str, int], int] = {}
    prelim_instances = []
    for gid, item in enumerate(fused_list, start=1):
        # Higher priority wins; tie-break by closer depth and higher confidence
        inst_score = item["priority"] * 100.0 + item["mean_conf"] * 10.0 - item["min_med_z"] * 0.5
        pids = item["pt_ids"]
        better = inst_score > pt_best_score[pids]
        if np.any(better):
            win = pids[better]
            pt_best_score[win] = inst_score
            thing_sem_ids[win] = item["sem_id"]
            thing_inst_ids[win] = gid
        prelim_instances.append((gid, item))

    # Estimate ground Z once for clean vehicle/pedestrian OBB grounding
    z_ground = float(np.percentile(xyz[:, 2], 4))

    # Re-index only surviving non-empty global instances consecutively 1..M
    instances_meta: List[dict] = []
    remap = np.zeros(len(prelim_instances) + 1, dtype=np.int32)
    new_gid = 0
    for old_gid, item in prelim_instances:
        m = thing_inst_ids == old_gid
        cnt = int(m.sum())
        min_req = max(8, int(round(SEMANTIC_CLASSES[item["sem_id"]].get("min_pts", 15) * min_pts_scale * 0.7)))
        if cnt < min_req:
            thing_sem_ids[m] = 0
            thing_inst_ids[m] = 0
            continue
        new_gid += 1
        remap[old_gid] = new_gid
        pts = xyz[m]
        obb = compute_oriented_3d_bbox(pts, int(item["sem_id"]), z_ground=z_ground)
        cams_seen = sorted({g["cam"] for g in item["members"]})
        rgb = get_instance_rgb(new_gid)

        for g in item["members"]:
            det_to_global[(g["cam"], g["det_idx"])] = new_gid

        instances_meta.append(
            {
                "instance_id": new_gid,
                "semantic_id": int(item["sem_id"]),
                "class_name": item["class_name"],
                "num_points": cnt,
                "mean_conf": round(item["mean_conf"], 3),
                "cameras": cams_seen,
                "cross_camera_fused": len(cams_seen) > 1,
                "rgb": list(rgb),
                "center": obb["center"],
                "extent": obb["extent"],
                "yaw_deg": obb["yaw_deg"],
                "min_bound": obb["min_bound"],
                "max_bound": obb["max_bound"],
                "obb_corners": obb["obb_corners"],
            }
        )

    thing_inst_ids = remap[thing_inst_ids]

    # Step 5: 3D BEV Oriented-Box Non-Maximum Suppression (3D OBB NMS)
    # Two distinct same-class physical vehicles/people cannot occupy the same 3D footprint!
    if len(instances_meta) > 1:
        def _bev_overlap_ratio(inst_a: dict, inst_b: dict) -> float:
            ra = (
                (float(inst_a["center"][0]), float(inst_a["center"][1])),
                (float(inst_a["extent"][0]), float(inst_a["extent"][1])),
                float(inst_a.get("yaw_deg", 0.0)),
            )
            rb = (
                (float(inst_b["center"][0]), float(inst_b["center"][1])),
                (float(inst_b["extent"][0]), float(inst_b["extent"][1])),
                float(inst_b.get("yaw_deg", 0.0)),
            )
            ret, pts_int = cv2.rotatedRectangleIntersection(ra, rb)
            if ret == cv2.INTERSECT_NONE or pts_int is None or len(pts_int) < 3:
                return 0.0
            hull = cv2.convexHull(pts_int)
            inter_area = float(cv2.contourArea(hull))
            area_min = max(1e-4, min(ra[1][0] * ra[1][1], rb[1][0] * rb[1][1]))
            return inter_area / area_min

        # Sort strongest first (most 3D support points * confidence)
        ranked = sorted(
            instances_meta,
            key=lambda x: x["num_points"] * (0.5 + x["mean_conf"]),
            reverse=True,
        )
        kept_meta: List[dict] = []
        dropped_ids: set = set()
        for cand in ranked:
            suppressed = False
            for prev in kept_meta:
                if cand["semantic_id"] != prev["semantic_id"]:
                    continue
                if _bev_overlap_ratio(cand, prev) > 0.25:
                    suppressed = True
                    break
            if suppressed:
                dropped_ids.add(cand["instance_id"])
            else:
                kept_meta.append(cand)

        if dropped_ids:
            # Clear suppressed duplicate points & re-index remaining instances cleanly 1..K
            for did in dropped_ids:
                m_drop = thing_inst_ids == did
                thing_inst_ids[m_drop] = 0
                thing_sem_ids[m_drop] = 0

            kept_meta.sort(key=lambda x: (x["semantic_id"], np.arctan2(x["center"][1], x["center"][0])))
            old_to_new: Dict[int, int] = {}
            new_remap = np.zeros(int(thing_inst_ids.max()) + 1, dtype=np.int32)
            for new_i, item in enumerate(kept_meta, start=1):
                old_i = item["instance_id"]
                old_to_new[old_i] = new_i
                new_remap[old_i] = new_i
                item["instance_id"] = new_i
                item["rgb"] = list(get_instance_rgb(new_i))

            thing_inst_ids = new_remap[thing_inst_ids]
            det_to_global = {
                k: old_to_new[v] for k, v in det_to_global.items() if v in old_to_new
            }
            instances_meta = kept_meta

    return thing_sem_ids, thing_inst_ids, instances_meta, det_to_global


def classify_stuff_geometry(
    xyz: np.ndarray,
    thing_mask: np.ndarray,
    scene: str = "auto",
) -> np.ndarray:
    """
    Classify non-thing background points into SemanticKITTI-style Stuff classes:
      40: road_ground (RANSAC horizontal ground plane)
      48: sidewalk_curb / desk_cabinet (slightly elevated horizontal surfaces)
      50: building_wall (vertical walls, fences, facades)
      52: structure_top (ceiling indoors / high canopy or tall structure outdoors)
    """
    N = len(xyz)
    stuff_sem = np.zeros(N, dtype=np.int32)
    bg_idx = np.flatnonzero(~thing_mask)
    if len(bg_idx) == 0:
        return stuff_sem

    bg_xyz = xyz[bg_idx]
    r_p90 = float(np.percentile(np.linalg.norm(bg_xyz[:, :2], axis=1), 90))
    is_outdoor = (scene == "outdoor") or (scene == "auto" and r_p90 > 6.5)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(bg_xyz)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=0.35 if is_outdoor else 0.22, max_nn=24
        )
    )
    normals = np.asarray(pcd.normals)
    abs_nz = np.abs(normals[:, 2])
    z = bg_xyz[:, 2]

    # 1. Ground / road plane via RANSAC on lower band
    z_p05 = float(np.percentile(z, 5))
    z_p95 = float(np.percentile(z, 95))
    low_mask = z <= (z_p05 + 0.50)
    z_floor = z_p05
    if int(low_mask.sum()) >= 200:
        low_pcd = o3d.geometry.PointCloud()
        low_pcd.points = o3d.utility.Vector3dVector(bg_xyz[low_mask])
        plane, inliers = low_pcd.segment_plane(
            distance_threshold=0.08 if is_outdoor else 0.06, ransac_n=3, num_iterations=400
        )
        if abs(plane[2]) > 0.85 and len(inliers) > 100:
            z_floor = float(np.median(bg_xyz[low_mask][inliers, 2]))

    if is_outdoor:
        is_floor = (z <= z_floor + 0.18) & (abs_nz > 0.70)
        is_floor |= z <= z_floor + 0.08
        is_top = (z >= z_floor + 2.6) & (~is_floor)
        is_wall = (~is_floor) & (~is_top) & (abs_nz < 0.55)
        is_sidewalk = (~is_floor) & (~is_top) & (~is_wall)
    else:
        is_floor = (z <= z_floor + 0.14) & (abs_nz > 0.65)
        is_floor |= z <= z_floor + 0.06
        z_ceil_thr = max(z_floor + 2.15, z_p95 - 0.35)
        is_top = (z >= z_ceil_thr) & (~is_floor)
        is_wall = (~is_floor) & (~is_top) & (abs_nz < 0.42)
        is_sidewalk = (~is_floor) & (~is_top) & (~is_wall)

    bg_sem = np.zeros(len(bg_idx), dtype=np.int32)
    bg_sem[is_sidewalk] = 48
    bg_sem[is_wall] = 50
    bg_sem[is_top] = 52
    bg_sem[is_floor] = 40

    stuff_sem[bg_idx] = bg_sem
    return stuff_sem


def colorize_semantic(sem_ids: np.ndarray) -> np.ndarray:
    """Return (N, 3) uint8 RGB colors for semantic segmentation."""
    N = len(sem_ids)
    rgb = np.full((N, 3), 58, dtype=np.uint8)
    for sid, cfg in SEMANTIC_CLASSES.items():
        m = sem_ids == sid
        if np.any(m):
            rgb[m] = cfg["rgb"]
    return rgb


def colorize_panoptic(
    sem_ids: np.ndarray,
    inst_ids: np.ndarray,
    rgb_mapped: Optional[np.ndarray] = None,
    stuff_rgb_blend: float = 0.0,
) -> np.ndarray:
    """
    Return (N, 3) uint8 RGB colors for KITTI-style Panoptic Segmentation:
      - Stuff classes (inst_id == 0): calm architectural semantic colors (optionally blended with RGB)
      - Thing instances (inst_id >= 1): vivid unique color per global 3D instance!
    """
    rgb = colorize_semantic(sem_ids).astype(np.float32)
    if rgb_mapped is not None and stuff_rgb_blend > 0.0:
        stuff = inst_ids == 0
        rgb[stuff] = (1.0 - stuff_rgb_blend) * rgb[stuff] + stuff_rgb_blend * rgb_mapped[stuff].astype(np.float32)

    for gid in np.unique(inst_ids):
        if gid <= 0:
            continue
        rgb[inst_ids == gid] = get_instance_rgb(int(gid))
    return np.clip(rgb, 0, 255).astype(np.uint8)


def save_colored_ply(path: Path, xyz: np.ndarray, rgb_u8: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(rgb_u8.astype(np.float64) / 255.0)
    o3d.io.write_point_cloud(str(path), pcd)


def compute_oriented_3d_bbox(
    pts: np.ndarray,
    sem_id: int,
    z_ground: Optional[float] = None,
) -> dict:
    """
    Compute a clean KITTI/nuScenes-style yaw-oriented 3D bounding box (OBB)
    using 2D minimum-area rotated rectangle on the horizontal (x, y) plane.
    """
    xy = pts[:, :2].astype(np.float32)
    z_lo = float(np.percentile(pts[:, 2], 2))
    z_hi = float(np.percentile(pts[:, 2], 98))

    # Ground vehicles & pedestrians flush to road plane if slightly above it
    if z_ground is not None and sem_id in (10, 11, 15, 18, 20, 30):
        if 0.0 < (z_lo - z_ground) < 0.85:
            z_lo = z_ground
        if sem_id == 10 and (z_hi - z_lo) < 1.25:
            z_hi = z_lo + 1.48
        elif sem_id == 30 and (z_hi - z_lo) < 1.35:
            z_hi = z_lo + 1.68

    if len(xy) >= 5:
        rect = cv2.minAreaRect(xy)
        (cx, cy), (w_r, h_r), ang_deg = rect
        # Ensure length >= width
        if w_r < h_r:
            length, width = float(h_r), float(w_r)
            yaw_deg = float(ang_deg + 90.0)
        else:
            length, width = float(w_r), float(h_r)
            yaw_deg = float(ang_deg)
    else:
        bmin2 = xy.min(axis=0)
        bmax2 = xy.max(axis=0)
        cx, cy = float(0.5 * (bmin2[0] + bmax2[0])), float(0.5 * (bmin2[1] + bmax2[1]))
        length, width = float(max(0.3, bmax2[0] - bmin2[0])), float(max(0.3, bmax2[1] - bmin2[1]))
        yaw_deg = 0.0

    # Clamp very thin partial-side vehicle strips to realistic minimum depth thickness (looks clean in 3D!)
    if sem_id == 10:
        length = float(np.clip(length, 1.8, 5.4))
        width = float(np.clip(width, 1.25, 2.3))
    elif sem_id in (18, 20):
        length = float(np.clip(length, 2.5, 10.5))
        width = float(np.clip(width, 1.6, 3.0))
    elif sem_id == 30:
        length = float(np.clip(length, 0.45, 1.1))
        width = float(np.clip(width, 0.40, 0.95))
    else:
        length = max(0.25, length)
        width = max(0.25, width)

    height = max(0.25, z_hi - z_lo)
    cz = 0.5 * (z_lo + z_hi)

    rad = np.deg2rad(yaw_deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    hl, hw = 0.5 * length, 0.5 * width
    local_xy = np.array(
        [[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]], dtype=np.float64
    )
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    world_xy = local_xy @ rot.T + np.array([cx, cy], dtype=np.float64)

    corners = np.vstack(
        [
            np.column_stack([world_xy, np.full(4, z_lo)]),
            np.column_stack([world_xy, np.full(4, z_hi)]),
        ]
    )
    bmin = corners.min(axis=0)
    bmax = corners.max(axis=0)
    return {
        "center": [round(cx, 4), round(cy, 4), round(cz, 4)],
        "extent": [round(length, 4), round(width, 4), round(height, 4)],
        "yaw_deg": round(yaw_deg, 2),
        "min_bound": [round(float(v), 4) for v in bmin],
        "max_bound": [round(float(v), 4) for v in bmax],
        "obb_corners": [[round(float(x), 4) for x in pt] for pt in corners],
    }


def build_bboxes_lineset(instances_meta: List[dict]) -> o3d.geometry.LineSet:
    """Create an Open3D LineSet containing crisp colored yaw-oriented 3D bounding boxes."""
    all_pts = []
    all_lines = []
    all_cols = []
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for inst in instances_meta:
        if "obb_corners" in inst and len(inst["obb_corners"]) == 8:
            corners = inst["obb_corners"]
        else:
            x0, y0, z0 = inst["min_bound"]
            x1, y1, z1 = inst["max_bound"]
            corners = [
                [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
            ]
        base = len(all_pts)
        all_pts.extend(corners)
        col = [c / 255.0 for c in inst["rgb"]]
        for a, b in edges:
            all_lines.append([base + a, base + b])
            all_cols.append(col)

    ls = o3d.geometry.LineSet()
    if all_pts:
        ls.points = o3d.utility.Vector3dVector(np.array(all_pts, dtype=np.float64))
        ls.lines = o3d.utility.Vector2iVector(np.array(all_lines, dtype=np.int32))
        ls.colors = o3d.utility.Vector3dVector(np.array(all_cols, dtype=np.float64))
    return ls


def draw_6cam_lidar_projection_grid(
    imgs_bgr: Dict[str, np.ndarray],
    cam_projs: Dict[str, dict],
    cam_order: List[str],
    out_path: Path,
    tile_w: int = 960,
    tile_h: int = 640,
) -> None:
    """Draw a 2x3 high-res 6-camera full-360 LiDAR depth projection verification grid."""
    tiles = []
    for idx, cam in enumerate(cam_order):
        im = imgs_bgr[cam].copy()
        H, W = im.shape[:2]
        proj = cam_projs[cam]
        vis = proj["vis"]
        u = np.round(proj["u"][vis]).astype(np.int32)
        v = np.round(proj["v"][vis]).astype(np.int32)
        z = proj["z"][vis]

        if len(z) > 0:
            z_norm = np.clip((z - 0.5) / 6.5, 0.0, 1.0)
            cm = cv2.applyColorMap((z_norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO).reshape(-1, 3)
            # Draw crisp 3px dots
            for px, py, col in zip(u[::1], v[::1], cm):
                if 1 <= px < W - 1 and 1 <= py < H - 1:
                    im[py - 1 : py + 2, px - 1 : px + 2] = col

        thumb = cv2.resize(im, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(thumb, (0, 0), (tile_w, 44), (16, 20, 28), -1)
        label = f"Cam{idx} ({cam}) | Mapped 3D pts: {len(z):,}"
        cv2.putText(thumb, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 238, 255), 2, cv2.LINE_AA)
        tiles.append(thumb)

    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    imwrite_unicode(out_path, grid, quality=93)


def draw_6cam_global_instance_grid(
    imgs_bgr: Dict[str, np.ndarray],
    dets_6cam: Dict[str, List[dict]],
    det_to_global: Dict[Tuple[str, int], int],
    cam_order: List[str],
    out_path: Path,
    tile_w: int = 960,
    tile_h: int = 640,
) -> None:
    """
    Draw a 2x3 high-res 6-camera synchronous YOLO instance segmentation grid where
    each 2D instance mask is colored & labeled with its UNIFIED GLOBAL 3D INSTANCE ID (#1..#M).
    """
    tiles = []
    for idx, cam in enumerate(cam_order):
        im = imgs_bgr[cam].copy()
        overlay = im.copy()
        dets = dets_6cam.get(cam, [])
        n_lifted = 0

        for det in dets:
            gid = det_to_global.get((cam, det["det_idx"]), 0)
            if gid > 0:
                r, g, b = get_instance_rgb(gid)
                n_lifted += 1
            else:
                r, g, b = SEMANTIC_CLASSES[det["sem_id"]]["rgb"]
            bgr = (b, g, r)
            mask = det["mask"]
            overlay[mask] = (0.45 * overlay[mask] + 0.55 * np.array(bgr, dtype=np.float32)).astype(np.uint8)

            # Contour
            cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, cnts, -1, bgr, 3)

        # Draw crisp bboxes & unified 3D instance tags after resizing for ultra-readable text
        thumb = cv2.resize(overlay, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        H, W = im.shape[:2]
        sx, sy = tile_w / float(W), tile_h / float(H)

        for det in dets:
            gid = det_to_global.get((cam, det["det_idx"]), 0)
            r, g, b = get_instance_rgb(gid) if gid > 0 else SEMANTIC_CLASSES[det["sem_id"]]["rgb"]
            bgr = (b, g, r)
            x1, y1, x2, y2 = [int(round(v)) for v in (
                det["bbox"][0] * sx, det["bbox"][1] * sy, det["bbox"][2] * sx, det["bbox"][3] * sy
            )]
            cv2.rectangle(thumb, (x1, y1), (x2, y2), bgr, 2)
            tag = f"#{gid} {det['class_name']} {det['conf']:.2f}" if gid > 0 else f"{det['class_name']} {det['conf']:.2f}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ty = max(th + 6, y1 - 4)
            cv2.rectangle(thumb, (x1, ty - th - 6), (x1 + tw + 8, ty + 2), bgr, -1)
            # Choose black or white text by luminance
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            txt_col = (15, 18, 22) if lum > 140 else (255, 255, 255)
            cv2.putText(thumb, tag, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, txt_col, 1, cv2.LINE_AA)

        cv2.rectangle(thumb, (0, 0), (tile_w, 44), (16, 20, 28), -1)
        header = f"Cam{idx} ({cam}) | 2D Det: {len(dets)} | 3D Global Inst: {n_lifted}"
        cv2.putText(thumb, header, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 232, 95), 2, cv2.LINE_AA)
        tiles.append(thumb)

    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    imwrite_unicode(out_path, grid, quality=93)


def render_360_panoptic_panorama(
    imgs_bgr: Dict[str, np.ndarray],
    dets_6cam: Dict[str, List[dict]],
    det_to_global: Dict[Tuple[str, int], int],
    cams: Dict[str, dict],
    xyz: np.ndarray,
    pano_rgb: np.ndarray,
    inst_ids: np.ndarray,
    out_path: Path,
    pano_w: int = 3600,
    pano_h: int = 620,
    el_min_deg: float = -28.0,
    el_max_deg: float = 22.0,
) -> None:
    """
    Stitch all 6 calibrated cameras into a seamless 360-deg cylindrical panorama using
    exact extrinsics, with translucent global 3D panoptic masks and projected 3D panoptic
    LiDAR points overlaid across the full 360-degree horizon.
    """
    # Build per-camera panoptic mask overlay images first
    cam_overlays: Dict[str, np.ndarray] = {}
    for cam, im_src in imgs_bgr.items():
        ov = im_src.copy()
        for det in dets_6cam.get(cam, []):
            gid = det_to_global.get((cam, det["det_idx"]), 0)
            if gid <= 0:
                continue
            r, g, b = get_instance_rgb(gid)
            bgr = np.array([b, g, r], dtype=np.float32)
            m = det["mask"]
            ov[m] = (0.50 * ov[m] + 0.50 * bgr).astype(np.uint8)
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov, cnts, -1, (int(b), int(g), int(r)), 4)
        cam_overlays[cam] = ov

    # Cylindrical ray grid: azimuth sweeps clockwise from +180 -> -180 (left-to-right natural panoramic order)
    az_grid = np.linspace(np.pi, -np.pi, pano_w, endpoint=False, dtype=np.float32)
    el_grid = np.linspace(np.deg2rad(el_max_deg), np.deg2rad(el_min_deg), pano_h, dtype=np.float32)
    az_m, el_m = np.meshgrid(az_grid, el_grid)

    cos_el = np.cos(el_m)
    dirs = np.stack([cos_el * np.cos(az_m), cos_el * np.sin(az_m), np.sin(el_m)], axis=-1).reshape(-1, 3)

    acc_rgb = np.zeros((pano_h * pano_w, 3), dtype=np.float32)
    acc_w = np.zeros((pano_h * pano_w, 1), dtype=np.float32)

    for cam, info in cams.items():
        R = info["T_lidar2cam"][:3, :3].astype(np.float32)
        K = info["K"].astype(np.float32)
        W, H = info["width"], info["height"]
        dc = dirs @ R.T
        z = dc[:, 2]
        front = z > 0.15
        idx = np.flatnonzero(front)
        if len(idx) == 0:
            continue
        inv_z = 1.0 / z[idx]
        u = K[0, 0] * dc[idx, 0] * inv_z + K[0, 2]
        v = K[1, 1] * dc[idx, 1] * inv_z + K[1, 2]
        in_b = (u >= 0.0) & (u < W - 1.0) & (v >= 0.0) & (v < H - 1.0)
        idx = idx[in_b]
        u = u[in_b]
        v = v[in_b]

        # Smooth cosine feather weight highest at optical center so 6-camera seams vanish completely!
        nx = np.abs((u - K[0, 2]) / (0.5 * W))
        ny = np.abs((v - K[1, 2]) / (0.5 * H))
        w_pix = np.clip(1.0 - np.maximum(nx, ny * 0.6), 0.02, 1.0) ** 3

        ui = np.round(u).astype(np.int32)
        vi = np.round(v).astype(np.int32)
        pix = cam_overlays[cam][vi, ui].astype(np.float32)
        acc_rgb[idx] += pix * w_pix[:, None]
        acc_w[idx] += w_pix[:, None]

    pano = np.where(acc_w > 1e-4, acc_rgb / np.maximum(acc_w, 1e-4), 18.0).reshape(pano_h, pano_w, 3).astype(np.uint8)

    # Project 3D panoptic LiDAR points directly onto the 360-deg panorama!
    r_xy = np.linalg.norm(xyz[:, :2], axis=1)
    r_3d = np.linalg.norm(xyz, axis=1)
    az_p = np.arctan2(xyz[:, 1], xyz[:, 0])
    el_p = np.arctan2(xyz[:, 2], np.maximum(r_xy, 1e-4))
    pu = np.round(((np.pi - az_p) / (2.0 * np.pi)) * pano_w).astype(np.int32) % pano_w
    pv = np.round(((np.deg2rad(el_max_deg) - el_p) / np.deg2rad(el_max_deg - el_min_deg)) * pano_h).astype(np.int32)
    in_p = (pv >= 2) & (pv < pano_h - 2) & (r_3d < 28.0)

    # Sort far-to-near so foreground object points sit cleanly on top
    idx_p = np.flatnonzero(in_p)
    ord_p = idx_p[np.argsort(r_3d[idx_p])[::-1]]
    for pid in ord_p:
        x_p, y_p = int(pu[pid]), int(pv[pid])
        r, g, b = int(pano_rgb[pid, 0]), int(pano_rgb[pid, 1]), int(pano_rgb[pid, 2])
        rad = 2 if inst_ids[pid] > 0 else 1
        cv2.circle(pano, (x_p, y_p), rad, (b, g, r), -1)

    # Subtle azimuth ruler bar at top (with 6 camera markers C0..C5)
    bar = np.full((38, pano_w, 3), (26, 20, 15), dtype=np.uint8)
    for deg in range(-180, 180, 30):
        x_d = int(round(((180.0 - deg) / 360.0) * pano_w)) % pano_w
        cv2.line(bar, (x_d, 26), (x_d, 38), (110, 125, 145), 1)
        cv2.putText(bar, f"{deg:+d}deg", (max(4, x_d - 22), 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (185, 198, 215), 1, cv2.LINE_AA)
    for cam, info in sorted(cams.items(), key=lambda kv: kv[1]["slot_id"]):
        az_c = info["azimuth_deg"]
        x_c = int(round(((180.0 - az_c) / 360.0) * pano_w)) % pano_w
        tag = f"C{info['slot_id']}:{cam}"
        cv2.putText(bar, tag, (max(8, min(pano_w - 150, x_c - 48)), 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 232, 255), 2, cv2.LINE_AA)

    full_pano = np.vstack([bar, pano])
    imwrite_unicode(out_path, full_pano, quality=94)


def run_panoptic_pipeline(
    dataset_dir: str | Path,
    output_dir: str | Path,
    calib_json: Optional[str] = None,
    yolo_weights: Optional[str] = None,
    imgsz: int = 1280,
    conf: float = 0.25,
    max_frames: int = 0,
    build_global_dense: bool = True,
    showcase_frame_idx: int = -1,
    scene: str = "auto",
    dense_r_max: float = 35.0,
    dense_voxel: float = 0.025,
    max_fuse_frames: int = 25,
    device: str = "cuda:0",
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict:
    """
    End-to-end 6-Camera KITTI-Panoptic pipeline.
    Returns summary dict with paths to all exported datasets, PLYs, and visualizations.
    """
    t0 = time.time()

    def report(pct: int, msg: str) -> None:
        print(f"[{pct:3d}%] {msg}", flush=True)
        if progress_cb:
            progress_cb(pct, msg)

    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    seq_dir = output_dir / "sequences" / "00"
    velo_dir = seq_dir / "velodyne"
    label_dir = seq_dir / "labels"
    ply_dir = seq_dir / "panoptic_ply"
    vis_dir = output_dir / "showcase"
    for d in (velo_dir, label_dir, ply_dir, vis_dir):
        d.mkdir(parents=True, exist_ok=True)

    report(5, "Loading verified 6-camera calibration...")
    cams = load_verified_6cam_calib(calib_json_path=calib_json)
    cam_order = [info["serial"] for info in sorted(cams.values(), key=lambda x: x["slot_id"])]
    for i in range(len(cam_order)):
        (seq_dir / f"image_{i}").mkdir(parents=True, exist_ok=True)
    save_calib_files(cams, seq_dir)
    write_semantickitti_yaml(output_dir / "semantic-kitti-6cam.yaml")

    report(10, f"Scanning synchronized 6-camera frames in {dataset_dir}...")
    frames = discover_dataset_frames(dataset_dir, cam_order)
    if max_frames > 0:
        frames = frames[:max_frames]
    if not frames:
        raise RuntimeError(f"No valid 6-camera synchronized frames found in {dataset_dir}")
    report(14, f"Found {len(frames)} complete 360-deg 6-camera frames.")

    weights = yolo_weights or find_default_yolo_weights()
    report(18, f"Loading YOLO segmentation model: {weights} on {device}...")
    from ultralytics import YOLO
    import torch
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    model = YOLO(weights)

    # Process per-frame SemanticKITTI sequence
    frame_summaries = []
    times_list = []
    showcase_idx = (len(frames) // 2) if showcase_frame_idx < 0 else min(showcase_frame_idx, len(frames) - 1)
    showcase_imgs_bgr = None
    showcase_dets = None

    for fi, fr in enumerate(frames):
        pct = 20 + int(55 * (fi / max(1, len(frames))))
        report(pct, f"Processing frame {fi:02d}/{len(frames)-1:02d} ({fr['frame_id']})...")

        xyz, inten = load_lidar_points(fr["lidar_path"])
        r = np.linalg.norm(xyz, axis=1)
        is_outdoor_fr = (scene == "outdoor") or (scene == "auto" and float(np.percentile(r, 90)) > 6.5)
        r_lo_cut = 1.25 if is_outdoor_fr else 0.35
        keep = (r >= r_lo_cut) & (r <= 60.0)
        xyz, inten = xyz[keep], inten[keep]
        imgs_bgr = {cam: balance_exposure(imread_unicode(fr["images"][cam])) for cam in cam_order}

        # Copy/link images into standard KITTI image_0..5/
        fid_str = f"{fi:06d}"
        for slot_i, cam in enumerate(cam_order):
            dst_img = seq_dir / f"image_{slot_i}" / f"{fid_str}.jpg"
            if not dst_img.exists():
                try:
                    os.link(str(fr["images"][cam]), str(dst_img))
                except OSError:
                    shutil.copy2(str(fr["images"][cam]), str(dst_img))

        cam_projs, rgb_mapped, best_cam_slot = project_all_cameras_and_color(
            xyz, cams, imgs_bgr, z_min=0.35, z_max=60.0,
            zbuf_grid_div=8 if is_outdoor_fr else 6,
            zbuf_abs_margin=0.35 if is_outdoor_fr else 0.22,
        )
        dets_6cam = run_6cam_yolo_segmentation(
            model, imgs_bgr, cam_order, imgsz=imgsz, conf=conf, device=device
        )

        thing_sem, thing_inst, inst_meta, det_to_global = lift_2d_instances_to_3d_and_fuse(
            xyz, cam_projs, dets_6cam, cams, min_pts_scale=0.55 if is_outdoor_fr else 1.0
        )
        stuff_sem = classify_stuff_geometry(xyz, thing_inst > 0, scene=scene)
        sem_final = np.where(thing_inst > 0, thing_sem, stuff_sem)
        panoptic_u32 = encode_panoptic_labels(sem_final, thing_inst)

        # Save official SemanticKITTI binary files
        xyzi = np.column_stack([xyz.astype(np.float32), inten.astype(np.float32)])
        xyzi.tofile(str(velo_dir / f"{fid_str}.bin"))
        panoptic_u32.tofile(str(label_dir / f"{fid_str}.label"))
        times_list.append(f"{fi * 1.5:.6e}")

        mapped_ratio = float(np.mean(best_cam_slot >= 0))
        n_fused = sum(1 for x in inst_meta if x["cross_camera_fused"])
        frame_summaries.append(
            {
                "kitti_frame": fid_str,
                "source_frame": fr["frame_id"],
                "num_points": int(len(xyz)),
                "mapped_6cam_ratio": round(mapped_ratio, 4),
                "num_instances": len(inst_meta),
                "num_cross_cam_fused": n_fused,
                "thing_points": int(np.sum(thing_inst > 0)),
            }
        )

        # Save per-frame PLY & overlays for showcase frame
        if fi == showcase_idx:
            showcase_imgs_bgr = imgs_bgr
            showcase_dets = dets_6cam
            sem_rgb = colorize_semantic(sem_final)
            pano_rgb = colorize_panoptic(sem_final, thing_inst)
            save_colored_ply(ply_dir / f"frame_{fid_str}_rgb.ply", xyz, rgb_mapped)
            save_colored_ply(ply_dir / f"frame_{fid_str}_semantic.ply", xyz, sem_rgb)
            save_colored_ply(ply_dir / f"frame_{fid_str}_panoptic.ply", xyz, pano_rgb)
            ls = build_bboxes_lineset(inst_meta)
            o3d.io.write_line_set(str(ply_dir / f"frame_{fid_str}_bboxes.ply"), ls)
            (ply_dir / f"frame_{fid_str}_instances.json").write_text(
                json.dumps(inst_meta, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    (seq_dir / "times.txt").write_text("\n".join(times_list) + "\n", encoding="utf-8")

    # Build Global Multi-Frame Dense 360-deg Panoptic Point Cloud (for crisp publication 3D showcase!)
    global_summary = {}
    if build_global_dense and showcase_imgs_bgr is not None and showcase_dets is not None:
        report(78, "Building dense 360-deg fused global 3D panoptic point cloud...")
        r_lo_g = 1.25 if scene == "outdoor" else 0.45
        g_xyz, g_inten = build_global_fused_cloud(
            frames, r_min=r_lo_g, r_max=dense_r_max, voxel_size=dense_voxel,
            max_fuse_frames=max_fuse_frames, center_idx=showcase_idx,
        )
        r_g = np.linalg.norm(g_xyz[:, :2], axis=1)
        is_outdoor_g = (scene == "outdoor") or (scene == "auto" and float(np.percentile(r_g, 90)) > 6.5)
        if is_outdoor_g and r_lo_g < 1.25:
            m_ego = np.linalg.norm(g_xyz, axis=1) >= 1.25
            g_xyz, g_inten = g_xyz[m_ego], g_inten[m_ego]
        g_projs, g_rgb, g_best_cam = project_all_cameras_and_color(
            g_xyz, cams, showcase_imgs_bgr, z_min=1.0 if is_outdoor_g else 0.40, z_max=dense_r_max,
            zbuf_grid_div=7 if is_outdoor_g else 5,
            zbuf_abs_margin=0.32 if is_outdoor_g else 0.18,
        )
        g_thing_sem, g_thing_inst, g_inst_meta, g_det_to_global = lift_2d_instances_to_3d_and_fuse(
            g_xyz, g_projs, showcase_dets, cams, min_pts_scale=1.0 if is_outdoor_g else 1.5
        )
        g_stuff_sem = classify_stuff_geometry(g_xyz, g_thing_inst > 0, scene=scene)
        g_sem = np.where(g_thing_inst > 0, g_thing_sem, g_stuff_sem)
        g_pano_u32 = encode_panoptic_labels(g_sem, g_thing_inst)

        g_sem_rgb = colorize_semantic(g_sem)
        g_pano_rgb = colorize_panoptic(g_sem, g_thing_inst)
        g_inst_only_rgb = colorize_panoptic(np.zeros_like(g_sem), g_thing_inst)

        # Save dense global SemanticKITTI binary + PLY suite
        np.column_stack([g_xyz.astype(np.float32), g_inten.astype(np.float32)]).tofile(
            str(ply_dir / "global_360_velodyne.bin")
        )
        g_pano_u32.tofile(str(ply_dir / "global_360_panoptic.label"))

        save_colored_ply(ply_dir / "global_360_rgb.ply", g_xyz, g_rgb)
        save_colored_ply(ply_dir / "global_360_semantic.ply", g_xyz, g_sem_rgb)
        save_colored_ply(ply_dir / "global_360_instance.ply", g_xyz, g_inst_only_rgb)
        save_colored_ply(ply_dir / "global_360_panoptic.ply", g_xyz, g_pano_rgb)
        o3d.io.write_line_set(
            str(ply_dir / "global_360_bboxes.ply"), build_bboxes_lineset(g_inst_meta)
        )
        (ply_dir / "global_360_instances.json").write_text(
            json.dumps(g_inst_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        report(86, "Rendering 6-camera projection, 360-deg stitched panorama & unified global instance overlays...")
        draw_6cam_lidar_projection_grid(
            showcase_imgs_bgr, g_projs, cam_order, vis_dir / "01_6cam_lidar_projection.jpg"
        )
        draw_6cam_global_instance_grid(
            showcase_imgs_bgr, showcase_dets, g_det_to_global, cam_order,
            vis_dir / "02_6cam_yolo_global_instances.jpg",
        )
        # Save 360-deg stitched cylindrical panoptic panorama + LiDAR overlay!
        render_360_panoptic_panorama(
            showcase_imgs_bgr, showcase_dets, g_det_to_global, cams, g_xyz, g_pano_rgb, g_thing_inst,
            vis_dir / "00_360_panorama_panoptic.jpg",
        )

        # Save NPZ cache for ultra-fast showcase rendering
        np.savez_compressed(
            str(ply_dir / "global_360_cache.npz"),
            xyz=g_xyz.astype(np.float32),
            rgb=g_rgb,
            sem=g_sem.astype(np.int32),
            inst=g_thing_inst.astype(np.int32),
            sem_rgb=g_sem_rgb,
            pano_rgb=g_pano_rgb,
            best_cam=g_best_cam,
        )

        class_counts = defaultdict(int)
        for imeta in g_inst_meta:
            class_counts[imeta["class_name"]] += 1

        global_summary = {
            "num_points": int(len(g_xyz)),
            "mapped_6cam_ratio": round(float(np.mean(g_best_cam >= 0)), 4),
            "num_global_instances": len(g_inst_meta),
            "num_cross_cam_fused": sum(1 for x in g_inst_meta if x["cross_camera_fused"]),
            "thing_points": int(np.sum(g_thing_inst > 0)),
            "stuff_points": int(np.sum(g_thing_inst == 0)),
            "class_instance_counts": dict(class_counts),
        }

    elapsed = time.time() - t0
    manifest = {
        "dataset_source": str(dataset_dir),
        "output_dir": str(output_dir),
        "yolo_weights": str(weights),
        "device": device,
        "num_frames": len(frames),
        "cameras": cam_order,
        "elapsed_sec": round(elapsed, 2),
        "global_360_summary": global_summary,
        "frames": frame_summaries,
    }
    (output_dir / "panoptic_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report(100, f"Done in {elapsed:.1f}s! Output -> {output_dir}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="6-Camera YOLO + 3D Panoptic Segmentation Pipeline (KITTI Format)")
    ap.add_argument("--input", required=True, help="Input 6-camera dataset folder")
    ap.add_argument("--output", required=True, help="Output KITTI-Panoptic dataset folder")
    ap.add_argument("--calib", default=None, help="Optional unified calib_6cam.json")
    ap.add_argument("--weights", default=None, help="YOLO-seg .pt weights path")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all frames")
    ap.add_argument("--showcase-idx", type=int, default=-1, help="-1 = middle frame")
    ap.add_argument("--scene", default="auto", choices=["auto", "outdoor", "indoor"])
    ap.add_argument("--dense-r-max", type=float, default=35.0)
    ap.add_argument("--dense-voxel", type=float, default=0.025)
    ap.add_argument("--max-fuse-frames", type=int, default=25)
    ap.add_argument("--no-global-dense", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    run_panoptic_pipeline(
        dataset_dir=args.input,
        output_dir=args.output,
        calib_json=args.calib,
        yolo_weights=args.weights,
        imgsz=args.imgsz,
        conf=args.conf,
        max_frames=args.max_frames,
        build_global_dense=not args.no_global_dense,
        showcase_frame_idx=args.showcase_idx,
        scene=args.scene,
        dense_r_max=args.dense_r_max,
        dense_voxel=args.dense_voxel,
        max_fuse_frames=args.max_fuse_frames,
        device=args.device,
    )


if __name__ == "__main__":
    main()
