# -*- coding: utf-8 -*-
"""Stage-2 Data Synchronization & Standardization Exporter.

Exports strict 1:1 frame-paired LiDAR (.ply) and 6-camera (.jpg) files named by identical timestamps
into two parallel folders:
  <session_dir>/lidar/<YYYYMMDD_HHMMSS_fff>.ply
  <session_dir>/CAM/<Slot>_<SN>/<YYYYMMDD_HHMMSS_fff>.jpg
"""

from __future__ import annotations

import csv
import json
import os
import re
import struct
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from lidar_recorder import quick_decode_hdl32e_packet


def _save_jpg_unicode(path: Path, bgr: np.ndarray, quality: int = 95) -> bool:
    """Unicode/Chinese-path-safe JPEG writer on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return False
    enc.tofile(str(path))
    return path.exists()


def _format_ts_stem(host_ts: float, used_stems: set[str]) -> str:
    base = datetime.fromtimestamp(host_ts).strftime("%Y%m%d_%H%M%S_%f")[:-3]
    stem = base
    suffix = 1
    while stem in used_stems:
        stem = f"{base}_{suffix}"
        suffix += 1
    used_stems.add(stem)
    return stem


def _cam_folder_display_name(raw_cam_dir_name: str, known_slots: Dict[str, str]) -> str:
    """Convert raw folder 'MV-CB060-10GC-S(DA4781827)' -> 'Cam1_DA4781827'."""
    m = re.search(r"\(([^)]+)\)", raw_cam_dir_name)
    sn = m.group(1) if m else raw_cam_dir_name
    slot = known_slots.get(sn)
    return f"{slot}_{sn}" if slot else sn


def write_binary_ply(path: Path | str, points_xyzi: np.ndarray) -> int:
    """Write Nx4 float32 [x, y, z, intensity] point cloud to standard binary little-endian .ply."""
    pts = np.asarray(points_xyzi, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError("points_xyzi must have shape (N, 3) or (N, 4)")
    if pts.shape[1] == 3:
        pts = np.hstack([pts, np.zeros((pts.shape[0], 1), dtype=np.float32)])
    else:
        pts = np.ascontiguousarray(pts[:, :4], dtype="<f4")

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = pts.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float intensity\n"
        "end_header\n"
    ).encode("ascii")
    with p.open("wb") as f:
        f.write(header)
        f.write(pts.tobytes())
    return n


def decode_pcap_scans(pcap_path: Path, max_scans: Optional[int] = None) -> List[Tuple[float, np.ndarray]]:
    """Decode HDL-32E PCAP into list of (host_ts, Nx4 float32 [x,y,z,intensity])."""
    scans: List[Tuple[float, np.ndarray]] = []
    try:
        import velodyne_decoder as vd

        cfg = vd.Config()
        cfg.model = vd.Model.HDL32E
        try:
            cfg.calibration = vd.get_bundled_calibration("HDL-32E.yml")
        except Exception:
            pass
        for _, (stamp, cloud) in enumerate(vd.read_pcap(str(pcap_path), cfg)):
            if cloud is None or len(cloud) == 0:
                continue
            arr = np.asarray(cloud)
            if arr.dtype.names:
                xyz_i = np.column_stack(
                    [
                        arr["x"].astype(np.float32),
                        arr["y"].astype(np.float32),
                        arr["z"].astype(np.float32),
                        arr["intensity"].astype(np.float32)
                        if "intensity" in arr.dtype.names
                        else np.zeros(len(arr), dtype=np.float32),
                    ]
                )
            else:
                xyz_i = arr[:, :4].astype(np.float32)
            host_ts = float(stamp.host) if hasattr(stamp, "host") else float(stamp)
            scans.append((host_ts, xyz_i))
            if max_scans is not None and len(scans) >= max_scans:
                break
        if scans:
            return scans
    except Exception:
        pass

    # Fallback: pure Python PCAP reader + built-in HDL-32E decoder
    accum: List[np.ndarray] = []
    last_az = -1.0
    scan_ts = 0.0
    with pcap_path.open("rb") as f:
        gh = f.read(24)
        if len(gh) < 24:
            return scans
        while True:
            rh = f.read(16)
            if len(rh) < 16:
                break
            ts_sec, ts_usec, incl_len, _ = struct.unpack("<IIII", rh)
            pkt = f.read(incl_len)
            if len(pkt) < 42 + 1206:
                continue
            payload = pkt[42:]
            if payload[0] != 0xFF or payload[1] != 0xEE:
                continue
            pts, az_last, _ = quick_decode_hdl32e_packet(payload)
            az_first = (payload[2] | (payload[3] << 8)) * 0.01
            ts = ts_sec + ts_usec * 1e-6
            if last_az >= 0 and az_first < last_az - 180.0 and accum:
                scans.append((scan_ts or ts, np.concatenate(accum, axis=0)))
                accum.clear()
                if max_scans is not None and len(scans) >= max_scans:
                    break
            if not accum:
                scan_ts = ts
            if pts.shape[0] > 0:
                accum.append(pts)
            last_az = az_last
    if accum and (max_scans is None or len(scans) < max_scans):
        scans.append((scan_ts, np.concatenate(accum, axis=0)))
    return scans


def _load_lift_series(lift_csv: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not lift_csv.exists():
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty
    ts_list, mm_list, h_list = [], [], []
    with lift_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                ts_list.append(float(row["host_ts"]))
                dh = float(row["delta_h_m"])
                mm = float(row["abs_height_mm"]) if "abs_height_mm" in row and row["abs_height_mm"] != "" else dh * 1000.0
                mm_list.append(mm)
                h_list.append(dh)
            except Exception:
                continue
    return (
        np.asarray(ts_list, dtype=np.float64),
        np.asarray(mm_list, dtype=np.float64),
        np.asarray(h_list, dtype=np.float64),
    )


def _load_cam_timestamps(cam_dir: Path) -> Tuple[Optional[Path], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    avis = sorted(cam_dir.glob("Video_*.avi"))
    avi = avis[0] if avis else None
    ts_csv = cam_dir / "frame_timestamps.csv"
    if not ts_csv.exists():
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return avi, empty_i, empty_f, empty_i, empty_i
    idxs, tss, tids, dev_tss = [], [], [], []
    with ts_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                idxs.append(int(row["frame_idx"]))
                tss.append(float(row["host_ts"]))
                tids.append(int(row.get("trigger_id", -1)))
                dev_tss.append(int(row.get("dev_timestamp_ticks", 0)))
            except Exception:
                continue
    return (
        avi,
        np.asarray(idxs, dtype=np.int64),
        np.asarray(tss, dtype=np.float64),
        np.asarray(tids, dtype=np.int64),
        np.asarray(dev_tss, dtype=np.int64),
    )


def _load_triggers(triggers_csv: Path) -> List[Dict[str, Any]]:
    if not triggers_csv.exists():
        return []
    rows = []
    with triggers_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                rows.append(
                    {
                        "trigger_id": int(r["trigger_id"]),
                        "lidar_scan_idx": int(r["lidar_scan_idx"]),
                        "lidar_host_ts": float(r["lidar_host_ts"]),
                        "trigger_host_ts": float(r["trigger_host_ts"]),
                    }
                )
            except Exception:
                continue
    return rows


def _extract_video_frames(avi_path: Path, target_indices: Dict[int, Path]) -> int:
    if not target_indices or not avi_path.exists():
        return 0
    cap = cv2.VideoCapture(str(avi_path))
    if not cap.isOpened():
        return 0
    saved = 0
    max_idx = max(target_indices.keys())
    cur = 0
    try:
        while cur <= max_idx:
            ret, frame = cap.read()
            if not ret:
                break
            if cur in target_indices:
                if _save_jpg_unicode(target_indices[cur], frame, quality=95):
                    saved += 1
            cur += 1
    finally:
        cap.release()
    return saved


def export_synchronized_session(
    session_dir: Path | str,
    output_root: Optional[Path | str] = None,
    scan_stride: int = 1,
    max_time_diff_ms: float = 250.0,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Export strict 1:1 timestamp-named PLY & 6-cam JPG pairs into <out>/lidar/ and <out>/CAM/."""
    log = log_cb or (lambda msg: None)
    sdir = Path(session_dir)
    # Support both new layout (<session>/raw/...) and legacy flat layout (<session>/...)
    raw_dir = sdir / "raw" if (sdir / "raw").is_dir() else sdir
    out_dir = Path(output_root) if output_root else sdir
    session_name = sdir.name

    # Load known camera slot map if available in session_meta.json
    known_slots: Dict[str, str] = {}
    meta_file = sdir / "session_meta.json"
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            known_slots = meta.get("camera_config", {}).get("known_slots", {})
        except Exception:
            pass

    pcaps = sorted(raw_dir.glob("*Velodyne*.pcap")) or sorted(raw_dir.glob("*.pcap"))
    if not pcaps:
        raise FileNotFoundError(f"会话目录中未找到 .pcap 文件: {raw_dir}")
    pcap_path = pcaps[0]

    log(f"[导出] 正在解析点云 PCAP: {pcap_path.name} ...")
    scans = decode_pcap_scans(pcap_path)
    if not scans:
        raise RuntimeError(f"无法从 {pcap_path.name} 解码出有效扫描帧")

    lidar_out_dir = out_dir / "lidar"
    cam_out_root = out_dir / "CAM"
    lidar_out_dir.mkdir(parents=True, exist_ok=True)
    cam_out_root.mkdir(parents=True, exist_ok=True)

    lift_ts, lift_mm, lift_h = _load_lift_series(raw_dir / "lift_height.csv")

    # Discover all camera folders in raw_dir
    cam_info: Dict[str, Tuple[Optional[Path], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    cam_disp: Dict[str, str] = {}
    for sub in sorted(raw_dir.iterdir()):
        if sub.is_dir() and (sub / "frame_timestamps.csv").exists():
            cam_info[sub.name] = _load_cam_timestamps(sub)
            cam_disp[sub.name] = _cam_folder_display_name(sub.name, known_slots)

    triggers = _load_triggers(raw_dir / "triggers.csv")
    max_dt_s = max_time_diff_ms / 1000.0
    scan_tss_all = np.asarray([s[0] for s in scans], dtype=np.float64)

    use_hw_triggers = len(triggers) > 0 and any(np.any(v[3] >= 0) for v in cam_info.values())
    per_cam_jobs: Dict[str, Dict[int, Path]] = {cname: {} for cname in cam_info}
    pair_rows: List[Dict[str, Any]] = []
    used_stems: set[str] = set()

    if use_hw_triggers:
        log(f"[导出] 检测到硬件触发记录 triggers.csv ({len(triggers)} 组)，按时间戳严格 1:1 写入 lidar/ 与 CAM/")
        pair_out_idx = 0
        skipped_incomplete = 0
        for trig in triggers[:: max(1, int(scan_stride))]:
            tid = trig["trigger_id"]
            t_ref = trig["trigger_host_ts"]
            scan_pos = int(np.argmin(np.abs(scan_tss_all - trig["lidar_host_ts"])))
            scan_ts, pts = scans[scan_pos]

            cam_matches: Dict[str, Tuple[int, float, int]] = {}
            all_matched = True
            for cname, (avi, f_idxs, f_tss, f_tids, f_dev) in cam_info.items():
                if avi is None or len(f_idxs) == 0:
                    all_matched = False
                    break
                matches = np.where(f_tids == tid)[0]
                if len(matches) > 0:
                    pos = int(matches[0])
                    cam_matches[cname] = (int(f_idxs[pos]), float(f_tss[pos] - t_ref), int(f_dev[pos]))
                else:
                    all_matched = False
                    break

            if not all_matched:
                skipped_incomplete += 1
                continue

            ts_stem = _format_ts_stem(t_ref, used_stems)
            ply_path = lidar_out_dir / f"{ts_stem}.ply"
            n_pts = write_binary_ply(ply_path, pts)

            dh = (
                float(np.interp(t_ref, lift_ts, lift_h))
                if len(lift_ts) >= 2
                else (float(lift_h[0]) if len(lift_ts) == 1 else 0.0)
            )
            abs_mm = (
                float(np.interp(t_ref, lift_ts, lift_mm))
                if len(lift_ts) >= 2
                else (float(lift_mm[0]) if len(lift_ts) == 1 else dh * 1000.0)
            )
            row: Dict[str, Any] = {
                "pair_idx": pair_out_idx,
                "timestamp_name": ts_stem,
                "trigger_id": tid,
                "scan_host_ts": f"{scan_ts:.6f}",
                "trigger_host_ts": f"{t_ref:.6f}",
                "abs_height_mm": f"{abs_mm:.3f}",
                "delta_h_m": f"{dh:.6f}",
                "point_count": n_pts,
                "lidar_ply": f"lidar/{ts_stem}.ply",
            }
            group_dev_ts: List[int] = []
            for cname, (frame_idx, dt, dev_ts) in cam_matches.items():
                disp = cam_disp[cname]
                jpg_path = cam_out_root / disp / f"{ts_stem}.jpg"
                per_cam_jobs[cname][frame_idx] = jpg_path
                row[f"{disp}_jpg"] = f"CAM/{disp}/{ts_stem}.jpg"
                row[f"{disp}_dt_ms"] = f"{dt * 1000.0:.2f}"
                if dev_ts > 0:
                    group_dev_ts.append(dev_ts)
            row["ptp_spread_us"] = f"{(max(group_dev_ts) - min(group_dev_ts)) / 1000.0:.2f}" if len(group_dev_ts) >= 2 else ""
            pair_rows.append(row)
            pair_out_idx += 1
        if skipped_incomplete > 0:
            log(f"[导出] 已剔除 {skipped_incomplete} 组边界不完整帧，保留 {pair_out_idx} 组严格 1:1 完整帧对")
        exported_scan_count = pair_out_idx
    else:
        selected_scans = scans[:: max(1, int(scan_stride))]
        pair_out_idx = 0
        for scan_ts, pts in selected_scans:
            cam_matches_ts: Dict[str, Tuple[int, float]] = {}
            all_matched = True
            for cname, (avi, f_idxs, f_tss, _, _) in cam_info.items():
                if len(f_tss) == 0 or avi is None:
                    all_matched = False
                    break
                pos = int(np.argmin(np.abs(f_tss - scan_ts)))
                dt = float(f_tss[pos] - scan_ts)
                if abs(dt) <= max_dt_s:
                    cam_matches_ts[cname] = (int(f_idxs[pos]), dt)
                else:
                    all_matched = False
                    break
            if cam_info and not all_matched:
                continue

            ts_stem = _format_ts_stem(scan_ts, used_stems)
            ply_path = lidar_out_dir / f"{ts_stem}.ply"
            n_pts = write_binary_ply(ply_path, pts)
            dh = (
                float(np.interp(scan_ts, lift_ts, lift_h))
                if len(lift_ts) >= 2
                else (float(lift_h[0]) if len(lift_ts) == 1 else 0.0)
            )
            abs_mm = (
                float(np.interp(scan_ts, lift_ts, lift_mm))
                if len(lift_ts) >= 2
                else (float(lift_mm[0]) if len(lift_ts) == 1 else dh * 1000.0)
            )
            row = {
                "pair_idx": pair_out_idx,
                "timestamp_name": ts_stem,
                "scan_host_ts": f"{scan_ts:.6f}",
                "abs_height_mm": f"{abs_mm:.3f}",
                "delta_h_m": f"{dh:.6f}",
                "point_count": n_pts,
                "lidar_ply": f"lidar/{ts_stem}.ply",
            }
            for cname, (frame_idx, dt) in cam_matches_ts.items():
                disp = cam_disp[cname]
                jpg_path = cam_out_root / disp / f"{ts_stem}.jpg"
                per_cam_jobs[cname][frame_idx] = jpg_path
                row[f"{disp}_jpg"] = f"CAM/{disp}/{ts_stem}.jpg"
                row[f"{disp}_dt_ms"] = f"{dt * 1000.0:.2f}"
            pair_rows.append(row)
            pair_out_idx += 1
        exported_scan_count = pair_out_idx

    # Parallel 6-camera AVI frame extraction (4x-5x faster -> cuts post-stop wait dramatically!)
    total_jpgs = 0
    active_cam_tasks = [(cname, cam_info[cname][0], jobs) for cname, jobs in per_cam_jobs.items() if cam_info[cname][0] and jobs]
    if active_cam_tasks:
        with ThreadPoolExecutor(max_workers=min(6, len(active_cam_tasks))) as pool:
            futs = {
                pool.submit(_extract_video_frames, avi, jobs): cname
                for cname, avi, jobs in active_cam_tasks
            }
            for fut in as_completed(futs):
                cname = futs[fut]
                cnt = fut.result()
                total_jpgs += cnt
                log(f"[导出] CAM/{cam_disp[cname]}: 已提取 {cnt} 张同名时间戳图像 (.jpg)")

    # Atomic write of sync_pairs.csv + completion marker so interrupted exports are immediately detectable
    sync_csv = out_dir / "sync_pairs.csv"
    if pair_rows:
        tmp_csv = out_dir / "sync_pairs.csv.tmp"
        with tmp_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
            writer.writeheader()
            writer.writerows(pair_rows)
        os.replace(str(tmp_csv), str(sync_csv))

    summary = {
        "session_name": session_name,
        "pcap_path": str(pcap_path),
        "sync_mode": "hardware_trigger_id" if use_hw_triggers else "host_timestamp_nearest",
        "exported_scans": exported_scan_count,
        "exported_images": total_jpgs,
        "cameras": [cam_disp[c] for c in cam_info],
        "lidar_dir": str(lidar_out_dir),
        "cam_dir": str(cam_out_root),
        "sync_csv": str(sync_csv),
        "completed_at": datetime.now().isoformat(),
    }
    tmp_sum = out_dir / "export_summary.json.tmp"
    tmp_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(str(tmp_sum), str(out_dir / "export_summary.json"))
    log(
        f"[导出] 帧帧对应完成! lidar/ 共 {exported_scan_count} 帧 .ply，CAM/ 共 {total_jpgs} 张同名 .jpg -> {out_dir}"
    )
    return summary
