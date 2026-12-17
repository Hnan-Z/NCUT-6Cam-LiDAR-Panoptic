"""
6-Camera + Velodyne LiDAR calibration utilities and occlusion-aware Z-buffer projection.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# Verified 6-camera ring in azimuth order (0, +60, +120, +180, -120, -60 deg)
DEFAULT_CAM_ORDER = [
    "DA7130249",  # ~  0 deg
    "DA7130251",  # ~ +60 deg
    "DA9168310",  # ~ +120 deg
    "DA4781843",  # ~ +180 deg
    "DA4781827",  # ~ -120 deg
    "DA9168307",  # ~ -60 deg
]

DEFAULT_V3_EXT_PATH = r"D:\NEW-Calib\calib\out\extrinsics_lidar2cam_v3.json"
DEFAULT_CAND_DIR = r"D:\Calib-Paper\paper_materials_20261026\标定板重新标定_20261101\交付参数_按采集组"

CAND_FILES = {
    "DA7130249": "calib-4_DA7130249_candidate.json",
    "DA4781843": "calib-1_DA4781843_candidate.json",
    "DA4781827": "calib-6_DA4781827_candidate.json",
    "DA9168307": "calib-5_DA9168307_candidate.json",
}


def load_verified_6cam_calib(
    calib_json_path: Optional[str] = None,
    v3_ext_path: str = DEFAULT_V3_EXT_PATH,
    cand_dir: str = DEFAULT_CAND_DIR,
    use_distortion: bool = False,
) -> Dict[str, dict]:
    """
    Load verified 6-camera calibration dictionary.
    Each entry contains:
      - serial: str
      - slot_id: int (0..5)
      - width, height: int
      - K: (3, 3) float64
      - dist: (5,) float64
      - T_lidar2cam: (4, 4) float64
      - azimuth_deg: float
      - use_distortion: bool
    """
    if calib_json_path and os.path.isfile(calib_json_path):
        with open(calib_json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        cams = {}
        for cam, info in raw["cameras"].items():
            cams[cam] = {
                "serial": cam,
                "slot_id": int(info["slot_id"]),
                "width": int(info["width"]),
                "height": int(info["height"]),
                "K": np.array(info["K"], dtype=np.float64),
                "dist": np.array(info["dist"], dtype=np.float64),
                "T_lidar2cam": np.array(info["T_lidar2cam"], dtype=np.float64),
                "azimuth_deg": float(info["azimuth_deg"]),
                "use_distortion": bool(info.get("use_distortion", use_distortion)),
            }
        return cams

    with open(v3_ext_path, "r", encoding="utf-8") as f:
        v3 = json.load(f)

    K_v3 = v3["K_used"]
    K_nom = np.array(
        [
            [K_v3["fx"] * 2.0, 0.0, K_v3["cx"] * 2.0],
            [0.0, K_v3["fy"] * 2.0, K_v3["cy"] * 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    cams: Dict[str, dict] = {}
    for idx, cam in enumerate(DEFAULT_CAM_ORDER):
        if cam in CAND_FILES:
            p = os.path.join(cand_dir, CAND_FILES[cam])
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            T = np.eye(4, dtype=np.float64)
            arr = np.array(d["lidar_to_camera"], dtype=np.float64)
            T[: arr.shape[0], : arr.shape[1]] = arr
            # Note: verified pixel-accurate indoor_recon_6cam_360 uses pinhole K_nom;
            # when use_distortion=True, use per-camera K + dist.
            if use_distortion and "camera_matrix" in d:
                K = np.array(d["camera_matrix"], dtype=np.float64)
                dist = np.array(d.get("distortion", [0, 0, 0, 0, 0]), dtype=np.float64)
            else:
                K = K_nom.copy()
                dist = np.zeros(5, dtype=np.float64)
            w = int(d.get("image_size", {}).get("width", 3072))
            h = int(d.get("image_size", {}).get("height", 2048))
        else:
            arr = np.array(v3["sensors"][cam]["T_lidar2cam"], dtype=np.float64)
            T = np.eye(4, dtype=np.float64)
            T[: arr.shape[0], : arr.shape[1]] = arr
            K = K_nom.copy()
            dist = np.zeros(5, dtype=np.float64)
            w, h = 3072, 2048

        fwd = T[:3, :3].T @ np.array([0.0, 0.0, 1.0])
        az = float(np.rad2deg(np.arctan2(fwd[1], fwd[0])))
        cams[cam] = {
            "serial": cam,
            "slot_id": idx,
            "width": w,
            "height": h,
            "K": K,
            "dist": dist,
            "T_lidar2cam": T,
            "azimuth_deg": az,
            "use_distortion": bool(use_distortion and np.any(dist != 0)),
        }
    return cams


def save_calib_files(cams: Dict[str, dict], out_dir: Path) -> None:
    """Write unified calib_6cam.json AND standard SemanticKITTI calib.txt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(cams.values(), key=lambda x: x["slot_id"])

    payload = {
        "format": "KITTI6Cam_Panoptic_Calibration_v1",
        "num_cameras": len(ordered),
        "cameras": {},
    }
    kitti_lines: List[str] = []

    for info in ordered:
        cam = info["serial"]
        sid = info["slot_id"]
        K = info["K"]
        T = info["T_lidar2cam"]
        payload["cameras"][cam] = {
            "slot_id": sid,
            "width": info["width"],
            "height": info["height"],
            "azimuth_deg": round(info["azimuth_deg"], 3),
            "K": K.tolist(),
            "dist": info["dist"].tolist(),
            "T_lidar2cam": T.tolist(),
            "use_distortion": info["use_distortion"],
        }
        P = np.zeros((3, 4), dtype=np.float64)
        P[:3, :3] = K
        kitti_lines.append(f"P{sid}: " + " ".join(f"{v:.12e}" for v in P.reshape(-1)))

    # Standard Tr (camera 0) + Tr_velo_to_cam0..5
    T0 = ordered[0]["T_lidar2cam"][:3, :4]
    kitti_lines.append("Tr: " + " ".join(f"{v:.12e}" for v in T0.reshape(-1)))
    for info in ordered:
        sid = info["slot_id"]
        Ti = info["T_lidar2cam"][:3, :4]
        kitti_lines.append(
            f"Tr_velo_to_cam{sid}: " + " ".join(f"{v:.12e}" for v in Ti.reshape(-1))
        )

    (out_dir / "calib_6cam.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "calib.txt").write_text("\n".join(kitti_lines) + "\n", encoding="utf-8")


def project_lidar_to_cam(
    pts_lidar: np.ndarray,
    cam_info: dict,
    z_min: float = 0.25,
    z_max: float = 80.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Project (N, 3) LiDAR points to camera image coordinates.
    Returns:
      idx: (M,) original point indices inside image bounds and depth range
      u:   (M,) float32 pixel x
      v:   (M,) float32 pixel y
      z:   (M,) float32 depth in camera frame (meters)
    """
    T = cam_info["T_lidar2cam"]
    K = cam_info["K"]
    W, H = cam_info["width"], cam_info["height"]

    pc = pts_lidar @ T[:3, :3].T + T[:3, 3]
    z_all = pc[:, 2]
    front = (z_all > z_min) & (z_all < z_max)
    idx_front = np.flatnonzero(front)
    if len(idx_front) == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float32)
        return empty_i, empty_f, empty_f, empty_f

    pc_f = pc[idx_front]
    if cam_info.get("use_distortion", False) and np.any(cam_info["dist"] != 0):
        uv, _ = cv2.projectPoints(
            pc_f.reshape(-1, 1, 3),
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            K,
            cam_info["dist"],
        )
        uv = uv.reshape(-1, 2)
        u_f, v_f = uv[:, 0], uv[:, 1]
    else:
        inv_z = 1.0 / pc_f[:, 2]
        u_f = K[0, 0] * pc_f[:, 0] * inv_z + K[0, 2]
        v_f = K[1, 1] * pc_f[:, 1] * inv_z + K[1, 2]

    in_img = (u_f >= 0.0) & (u_f < W - 1.0) & (v_f >= 0.0) & (v_f < H - 1.0)
    idx = idx_front[in_img]
    return (
        idx.astype(np.int64),
        u_f[in_img].astype(np.float32),
        v_f[in_img].astype(np.float32),
        pc_f[in_img, 2].astype(np.float32),
    )


def zbuffer_visibility_mask(
    u: np.ndarray,
    v: np.ndarray,
    z: np.ndarray,
    width: int,
    height: int,
    grid_div: int = 8,
    kernel_size: int = 3,
    abs_margin: float = 0.22,
    rel_margin: float = 0.06,
) -> np.ndarray:
    """
    Occlusion-aware Z-buffer visibility filter.
    Builds a coarse minimum-depth grid (width/grid_div x height/grid_div), applies a
    morphological min filter so foreground objects block background wall points from
    stealing foreground 2D RGB or segmentation labels.
    Returns boolean mask of length len(u) (True = visible foreground surface).
    """
    if len(u) == 0:
        return np.empty(0, dtype=bool)

    gw = max(1, width // grid_div)
    gh = max(1, height // grid_div)
    ug = np.clip((u / grid_div).astype(np.int32), 0, gw - 1)
    vg = np.clip((v / grid_div).astype(np.int32), 0, gh - 1)

    z_grid = np.full((gh, gw), np.inf, dtype=np.float32)
    np.minimum.at(z_grid, (vg, ug), z)

    # Dilate minimum depth slightly so sparse LiDAR rings on a foreground person/monitor
    # occlude background points seen right between adjacent scan lines
    z_clean = np.where(np.isfinite(z_grid), z_grid, 1e6).astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    z_min_nb = cv2.erode(z_clean, k)

    z_ref = z_min_nb[vg, ug]
    tol = np.maximum(abs_margin, rel_margin * z_ref)
    return z <= (z_ref + tol)


def balance_exposure(
    im_bgr: np.ndarray, target_luma: float = 122.0, min_gain: float = 0.88, max_gain: float = 1.95
) -> np.ndarray:
    """Harmonize brightness across all 6 cameras for seamless 360-degree RGB mapping."""
    gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
    p55 = float(np.percentile(gray, 55))
    gain = float(np.clip(target_luma / max(p55, 20.0), min_gain, max_gain))
    if abs(gain - 1.0) > 0.08:
        return np.clip(im_bgr.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return im_bgr


def imread_unicode(path: str | Path) -> np.ndarray:
    """Read image safely on Windows paths containing Chinese characters."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return im


def imwrite_unicode(path: str | Path, img: np.ndarray, quality: int = 92) -> None:
    """Write image safely on Windows paths containing Chinese characters."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, enc = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    enc.tofile(str(p))
