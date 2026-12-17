# -*- coding: utf-8 -*-
"""Batch-complete D:\\catchData exports, verify 6-camera LiDAR projection, and build KITTI-6Cam dataset."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from exporter import export_synchronized_session

CAM_ORDER = [
    ("image_0", "Cam1_DA4781827", "DA4781827"),
    ("image_1", "Cam2_DA4781843", "DA4781843"),
    ("image_2", "Cam3_DA7130249", "DA7130249"),
    ("image_3", "Cam4_DA7130251", "DA7130251"),
    ("image_4", "Cam5_DA9168307", "DA9168307"),
    ("image_5", "Cam6_DA9168310", "DA9168310"),
]


def read_ply_xyzi(ply_path: Path) -> np.ndarray:
    """Fast binary PLY reader for float32 [x, y, z, intensity]."""
    with ply_path.open("rb") as f:
        n = 0
        while True:
            line = f.readline().decode("ascii", "ignore").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            if line == "end_header":
                break
        raw = f.read(n * 16)
    return np.frombuffer(raw, dtype="<f4").reshape(n, 4).copy()


def load_calib_6cam(calib_root: Path, v3_json: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Load intrinsics (3072x2048) & LiDAR->Cam extrinsics for all 6 cameras."""
    calib: Dict[str, Dict[str, Any]] = {}
    v3_data = None
    if v3_json and v3_json.exists():
        try:
            v3_data = json.loads(v3_json.read_text(encoding="utf-8"))
        except Exception:
            v3_data = None

    for _, _, sn in CAM_ORDER:
        cdir = calib_root / sn
        intr_p = cdir / "intrinsics.json"
        extr_p = cdir / "extrinsics.json"
        if not (intr_p.exists() and extr_p.exists()):
            continue
        intr = json.loads(intr_p.read_text(encoding="utf-8"))
        extr = json.loads(extr_p.read_text(encoding="utf-8"))
        K = np.asarray(intr["camera_matrix"], dtype=np.float64)
        D = np.asarray(intr.get("distortion", [0, 0, 0, 0, 0]), dtype=np.float64)
        T = np.asarray(extr["lidar_to_camera"], dtype=np.float64)
        if T.shape == (4, 4):
            T34 = T[:3, :4]
        else:
            T34 = T
        entry: Dict[str, Any] = {
            "K": K,
            "D": D,
            "T_lidar2cam": T34,
            "source": "Project-New/CAM/_Calib",
        }
        # Also store v3 candidate if present for comparison
        if v3_data and sn in v3_data.get("sensors", {}):
            s = v3_data["sensors"][sn]
            entry["T_v3"] = np.asarray(s["T_lidar2cam"], dtype=np.float64)[:3, :4]
            ku = v3_data["K_used"]
            # v3 K_used was at 1536x1024 -> scale x2 to 3072x2048
            entry["K_v3"] = np.array(
                [
                    [ku["fx"] * 2.0, 0.0, ku["cx"] * 2.0],
                    [0.0, ku["fy"] * 2.0, ku["cy"] * 2.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
        calib[sn] = entry
    return calib


def save_jpg_unicode(path: Path, bgr: np.ndarray, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if ok:
        enc.tofile(str(path))


def read_jpg_unicode(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def render_projection_check(
    session_dir: Path,
    calib: Dict[str, Dict[str, Any]],
    out_dir: Path,
    frame_idx: int = 10,
    use_v3: bool = False,
) -> Path:
    """Project one LiDAR .ply onto all 6 synchronized camera images and save a 2x3 verification grid."""
    plys = sorted((session_dir / "lidar").glob("*.ply"))
    if not plys:
        raise FileNotFoundError(f"No PLY files in {session_dir / 'lidar'}")
    ply_p = plys[min(frame_idx, len(plys) - 1)]
    ts_stem = ply_p.stem
    pts = read_ply_xyzi(ply_p)
    xyz = pts[:, :3].astype(np.float64)

    tiles: List[np.ndarray] = []
    for _, cam_dir_name, sn in CAM_ORDER:
        jpg_p = session_dir / "CAM" / cam_dir_name / f"{ts_stem}.jpg"
        img = read_jpg_unicode(jpg_p)
        if img is None:
            tile = np.zeros((512, 768, 3), dtype=np.uint8)
            cv2.putText(tile, f"{cam_dir_name} MISSING", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            tiles.append(tile)
            continue

        h, w = img.shape[:2]
        c = calib.get(sn)
        in_cnt = 0
        tag = "Project-New"
        if c is not None:
            if use_v3 and "T_v3" in c:
                K = c["K_v3"]
                T = c["T_v3"]
                D = np.zeros(5)
                tag = "v3"
            else:
                K = c["K"]
                T = c["T_lidar2cam"]
                D = c["D"]

            R = T[:, :3]
            t = T[:, 3]
            p_cam = xyz @ R.T + t[None, :]
            z = p_cam[:, 2]
            front = z > 0.5
            p_f = p_cam[front]
            z_f = z[front]

            if len(p_f) > 0:
                if np.any(np.abs(D) > 1e-8):
                    uv, _ = cv2.projectPoints(p_f, np.zeros(3), np.zeros(3), K, D)
                    uv = uv.reshape(-1, 2)
                else:
                    proj = p_f @ K.T
                    uv = proj[:, :2] / proj[:, 2:3]

                u = np.round(uv[:, 0]).astype(np.int32)
                v = np.round(uv[:, 1]).astype(np.int32)
                valid = (u >= 0) & (u < w) & (v >= 0) & (v < h)
                u, v, z_v = u[valid], v[valid], z_f[valid]
                in_cnt = len(u)

                # Color by depth (2m = red -> 25m = blue)
                depth_norm = np.clip((z_v - 1.5) / 25.0, 0.0, 1.0)
                cmap = cv2.applyColorMap((depth_norm * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET).reshape(-1, 3)
                # Sort far-to-near so closer points draw on top (simple Z-buffer)
                order = np.argsort(-z_v)
                for uu, vv, col in zip(u[order], v[order], cmap[order]):
                    cv2.circle(img, (int(uu), int(vv)), 3, (int(col[0]), int(col[1]), int(col[2])), -1)

        tile = cv2.resize(img, (768, 512), interpolation=cv2.INTER_AREA)
        cv2.putText(
            tile,
            f"{cam_dir_name} [{tag}] | {in_cnt} pts",
            (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        tiles.append(tile)

    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])
    suffix = "v3" if use_v3 else "calib0413"
    out_path = out_dir / f"proj_check_{session_dir.name}_{ts_stem}_{suffix}.jpg"
    save_jpg_unicode(out_path, grid, quality=92)
    return out_path


def complete_incomplete_sessions(catch_root: Path) -> List[Path]:
    """Re-export any session whose sync_pairs.csv is missing or whose 6 CAM folders are incomplete."""
    sessions = sorted([p for p in catch_root.iterdir() if p.is_dir() and (p / "raw").is_dir()])
    for sdir in sessions:
        sp = sdir / "sync_pairs.csv"
        ply_n = len(list((sdir / "lidar").glob("*.ply"))) if (sdir / "lidar").exists() else 0
        cam_ok = False
        if (sdir / "CAM").exists():
            cdirs = [d for d in (sdir / "CAM").iterdir() if d.is_dir()]
            if len(cdirs) == 6 and ply_n > 0:
                cam_ok = all(len(list(d.glob("*.jpg"))) == ply_n for d in cdirs)

        if sp.exists() and cam_ok:
            print(f"[SKIP] {sdir.name}: already complete ({ply_n} strict 1:1 pairs)", flush=True)
            continue

        print(f"\n[RECOVER] Re-exporting incomplete session: {sdir.name} ...", flush=True)
        for sub in ("lidar", "CAM"):
            p = sdir / sub
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
        t0 = time.perf_counter()
        summary = export_synchronized_session(
            sdir,
            output_root=sdir,
            scan_stride=1,
            max_time_diff_ms=250.0,
            log_cb=lambda m: print("  " + m, flush=True),
        )
        print(
            f"[OK] {sdir.name} recovered in {time.perf_counter()-t0:.1f}s -> "
            f"{summary['exported_scans']} PLY + {summary['exported_images']} JPG",
            flush=True,
        )
    return sessions


def write_kitti_calib_txt(path: Path, calib: Dict[str, Dict[str, Any]]) -> None:
    """Write standard KITTI-6Cam calib.txt (P0..P5, D0..D5, Tr_0..Tr_5, Tr_velo_to_cam)."""
    lines: List[str] = []
    for idx, (_, _, sn) in enumerate(CAM_ORDER):
        c = calib.get(sn)
        if c is None:
            K = np.eye(3)
            T = np.eye(4)[:3, :4]
            D = np.zeros(5)
        else:
            K = c["K"]
            T = c["T_lidar2cam"]
            D = c["D"]
        P = np.zeros((3, 4), dtype=np.float64)
        P[:3, :3] = K
        lines.append(f"P{idx}: " + " ".join(f"{v:.12e}" for v in P.reshape(-1)))
    for idx, (_, _, sn) in enumerate(CAM_ORDER):
        c = calib.get(sn)
        D = c["D"] if c is not None else np.zeros(5)
        lines.append(f"D{idx}: " + " ".join(f"{v:.12e}" for v in D.reshape(-1)))
    for idx, (_, _, sn) in enumerate(CAM_ORDER):
        c = calib.get(sn)
        T = c["T_lidar2cam"] if c is not None else np.eye(4)[:3, :4]
        lines.append(f"Tr_velo_to_cam_{idx}: " + " ".join(f"{v:.12e}" for v in T.reshape(-1)))
    # Alias Tr: default to Cam1 (image_0) for standard SemanticKITTI loaders
    c0 = calib.get(CAM_ORDER[0][2])
    T0 = c0["T_lidar2cam"] if c0 is not None else np.eye(4)[:3, :4]
    lines.append("Tr: " + " ".join(f"{v:.12e}" for v in T0.reshape(-1)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(str(src), str(dst))
    except OSError:
        shutil.copy2(str(src), str(dst))


def build_kitti_dataset(
    catch_root: Path,
    kitti_root: Path,
    calib: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Convert all completed D:\\catchData sessions into standard KITTI-6Cam sequence format."""
    seq_root = kitti_root / "sequences"
    seq_root.mkdir(parents=True, exist_ok=True)

    sessions = sorted([p for p in catch_root.iterdir() if p.is_dir() and (p / "sync_pairs.csv").exists()])
    manifest_seqs: List[Dict[str, Any]] = []
    grand_frames = 0

    for seq_idx, sdir in enumerate(sessions):
        seq_id = f"{seq_idx:02d}"
        out_seq = seq_root / seq_id
        velo_dir = out_seq / "velodyne"
        velo_dir.mkdir(parents=True, exist_ok=True)
        for img_dir_name, _, _ in CAM_ORDER:
            (out_seq / img_dir_name).mkdir(parents=True, exist_ok=True)

        rows = list(csv.DictReader((sdir / "sync_pairs.csv").open("r", encoding="utf-8")))
        if not rows:
            continue

        t0 = float(rows[0]["trigger_host_ts"])
        rel_times: List[str] = []
        unix_lines: List[str] = ["frame_id,timestamp_name,trigger_host_ts,scan_host_ts,abs_height_mm,delta_h_m,ptp_spread_us"]
        height_lines: List[str] = []
        ptps: List[float] = []

        valid_idx = 0
        for r in rows:
            ts_name = r["timestamp_name"]
            ply_p = sdir / "lidar" / f"{ts_name}.ply"
            if not ply_p.exists():
                ply_p = Path(r["lidar_ply"])
            if not ply_p.exists():
                continue
            # Verify all 6 jpgs exist (resolve relative to sdir first so moved sessions always work!)
            jpg_paths: List[Tuple[str, Path]] = []
            all_ok = True
            for img_dir_name, cam_disp, _ in CAM_ORDER:
                jp = sdir / "CAM" / cam_disp / f"{ts_name}.jpg"
                if not jp.exists():
                    jp = Path(r.get(f"{cam_disp}_jpg", ""))
                if not jp.exists():
                    all_ok = False
                    break
                jpg_paths.append((img_dir_name, jp))
            if not all_ok:
                continue

            fid = f"{valid_idx:06d}"
            # Convert PLY [x, y, z, intensity(0..255)] -> KITTI .bin float32 [x, y, z, reflectance(0..1)]
            xyzi = read_ply_xyzi(ply_p)
            xyzi[:, 3] = np.clip(xyzi[:, 3] / 255.0, 0.0, 1.0)
            xyzi.astype("<f4").tofile(str(velo_dir / f"{fid}.bin"))

            # Hardlink 6 synchronized 3072x2048 camera frames (zero extra disk bloat, standard .jpg files)
            for img_dir_name, jp in jpg_paths:
                _link_or_copy(jp, out_seq / img_dir_name / f"{fid}.jpg")

            t_cur = float(r["trigger_host_ts"])
            rel_times.append(f"{t_cur - t0:.6e}")
            unix_lines.append(
                f"{fid},{r['timestamp_name']},{r['trigger_host_ts']},{r['scan_host_ts']},"
                f"{r.get('abs_height_mm','0.000')},{r.get('delta_h_m','0.000000')},{r.get('ptp_spread_us','')}"
            )
            height_lines.append(f"{r.get('delta_h_m','0.000000')}")
            try:
                ptps.append(float(r["ptp_spread_us"]))
            except Exception:
                pass
            valid_idx += 1

        write_kitti_calib_txt(out_seq / "calib.txt", calib)
        (out_seq / "times.txt").write_text("\n".join(rel_times) + "\n", encoding="utf-8")
        (out_seq / "timestamps_unix.txt").write_text("\n".join(unix_lines) + "\n", encoding="utf-8")
        (out_seq / "lift_delta_h.txt").write_text("\n".join(height_lines) + "\n", encoding="utf-8")

        seq_meta = {
            "sequence_id": seq_id,
            "source_session": sdir.name,
            "frames": valid_idx,
            "cameras": {img_dir: f"{cam_disp} ({sn})" for img_dir, cam_disp, sn in CAM_ORDER},
            "ptp_spread_median_us": round(float(np.median(ptps)), 2) if ptps else None,
            "calib_source": "D:/Project-New/CAM/_Calib (verify after focus adjustment)",
        }
        (out_seq / "meta.json").write_text(json.dumps(seq_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        manifest_seqs.append(seq_meta)
        grand_frames += valid_idx
        print(f"[KITTI] Sequence {seq_id} ({sdir.name}): {valid_idx} frames -> {out_seq}", flush=True)

    manifest = {
        "dataset_name": "Traffic_6Cam_HDL32E_KITTI",
        "format": "KITTI / SemanticKITTI 6-Camera Extension",
        "source_root": str(catch_root),
        "total_sequences": len(manifest_seqs),
        "total_frames": grand_frames,
        "total_images": grand_frames * 6,
        "velodyne_format": "float32 little-endian [x, y, z, reflectance_0_to_1], 4 floats/point",
        "camera_mapping": {img_dir: f"{cam_disp} ({sn})" for img_dir, cam_disp, sn in CAM_ORDER},
        "sequences": manifest_seqs,
    }
    (kitti_root / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Recover D:\\catchData and build KITTI-6Cam dataset")
    parser.add_argument("--catch-root", default=r"D:\catchData")
    parser.add_argument("--kitti-root", default=r"D:\catchData_KITTI")
    parser.add_argument("--calib-root", default=r"D:\Project-New\CAM\_Calib")
    parser.add_argument("--v3-json", default=r"D:\NEW-Calib\calib\out\extrinsics_lidar2cam_v3.json")
    args = parser.parse_args()

    catch_root = Path(args.catch_root)
    kitti_root = Path(args.kitti_root)
    calib = load_calib_6cam(Path(args.calib_root), Path(args.v3_json))

    print("=== STEP 1: Recovering incomplete sessions in D:\\catchData ===", flush=True)
    complete_incomplete_sessions(catch_root)

    print("\n=== STEP 2: Rendering 6-camera LiDAR projection calibration check ===", flush=True)
    check_dir = kitti_root / "calib_check"
    check_dir.mkdir(parents=True, exist_ok=True)
    sample_session = catch_root / "20261216_160034"
    if sample_session.exists():
        p1 = render_projection_check(sample_session, calib, check_dir, frame_idx=10, use_v3=False)
        p2 = render_projection_check(sample_session, calib, check_dir, frame_idx=10, use_v3=True)
        print(f"  Saved calib check (Project-New 6-cam): {p1}", flush=True)
        print(f"  Saved calib check (v3 4-cam):          {p2}", flush=True)

    print("\n=== STEP 3: Building KITTI-6Cam dataset at D:\\catchData_KITTI ===", flush=True)
    manifest = build_kitti_dataset(catch_root, kitti_root, calib)
    print(
        f"\n>>> ALL DONE! {manifest['total_sequences']} sequences, "
        f"{manifest['total_frames']} synchronized frames ({manifest['total_images']} 6MP images) -> {kitti_root}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
