# -*- coding: utf-8 -*-
"""Unified synchronized acquisition coordinator with LiDAR-driven GigE Action1 hardware trigger & PTP."""

from __future__ import annotations

import csv
import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from camera_manager import MultiCameraManager, SimulatedCameraManager, compute_bandwidth_budget
from config_loader import ensure_project_layout
from exporter import decode_pcap_scans, write_binary_ply
from lidar_recorder import SimulatedLidarSender, VelodyneLidarManager
from lift_tracker import LiftHeightTracker


class AcquisitionCoordinator:
    """Orchestrates atomic start/stop recording, LiDAR-locked Action1 triggers, and calibration snapshots."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        simulate: bool = False,
        log_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.cfg = cfg
        self.simulate = simulate
        self._log = log_cb or (lambda msg: None)
        self.dirs = ensure_project_layout(cfg["project_root"])
        self.sync_cfg = cfg.setdefault(
            "sync",
            {
                "mode": "lidar_action",
                "lidar_scan_divider": 5,
                "enable_ptp": True,
                "action_device_key": 1,
                "action_group_key": 1,
                "action_group_mask": 1,
                "auto_align_camera_ip": True,
            },
        )

        lidar_cfg = cfg["lidar"]
        self.lidar = VelodyneLidarManager(
            bind_ip=lidar_cfg.get("bind_ip", "0.0.0.0"),
            data_port=int(lidar_cfg.get("data_port", 2368)),
            position_port=int(lidar_cfg.get("position_port", 8308)),
            record_position_port=bool(lidar_cfg.get("record_position_port", True)),
            recv_buf_mb=int(lidar_cfg.get("socket_recv_buffer_mb", 16)),
            log_cb=self._log,
        )
        self._sim_lidar: Optional[SimulatedLidarSender] = None

        if simulate:
            self.cameras = SimulatedCameraManager(cfg["cameras"], sync_cfg=self.sync_cfg, log_cb=self._log)
        else:
            self.cameras = MultiCameraManager(
                cfg.get("mvs_sdk_path"), cfg["cameras"], sync_cfg=self.sync_cfg, log_cb=self._log
            )

        self.lift = LiftHeightTracker(cfg["lift"], log_cb=self._log)

        self._recording = False
        self._rec_op_lock = threading.Lock()
        self._current_session_dir: Optional[Path] = None
        self._session_t0: float = 0.0
        self._session_meta: Dict[str, Any] = {}

        # Hardware Action1 trigger state
        self._trig_lock = threading.Lock()
        self._trig_fp = None
        self._trig_writer = None
        self._trig_counter = 0
        self._trig_armed = False
        self._preview_scan_counter = 0
        self.lidar.set_scan_callback(self._on_lidar_scan_wrap)

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def current_session_dir(self) -> Optional[Path]:
        return self._current_session_dir

    @property
    def trigger_count(self) -> int:
        return self._trig_counter

    def get_bandwidth_budget(self) -> Dict[str, Any]:
        cstats = self.cameras.get_all_stats()
        n_cams = max(1, len(cstats)) if cstats else 6
        mode = str(self.sync_cfg.get("mode", "lidar_action")).lower()
        fps = (
            10.0 / max(1, int(self.sync_cfg.get("lidar_scan_divider", 5)))
            if mode == "lidar_action"
            else float(self.cfg["cameras"].get("target_fps", 2.0))
        )
        return compute_bandwidth_budget(
            num_cameras=n_cams,
            fps=fps,
            nic_link_mbps=float(self.cfg["cameras"].get("nic_link_mbps", 1000)),
        )

    def _on_lidar_scan_wrap(self, scan_idx: int, host_ts: float, sensor_ts_us: int, is_rec: bool) -> None:
        """Fired immediately when Velodyne HDL-32E azimuth crosses 0 deg -> fires Action1 broadcast trigger."""
        if str(self.sync_cfg.get("mode", "lidar_action")).lower() != "lidar_action":
            return
        divider = max(1, int(self.sync_cfg.get("lidar_scan_divider", 5)))

        if is_rec:
            if not self._trig_armed:
                return
            if scan_idx % divider != 0:
                return
            with self._trig_lock:
                if not self._trig_armed:
                    return
                tid = self._trig_counter
                self._trig_counter += 1
                t_cmd = time.time()
                lst = self.lift.get_state()
                ret = self.cameras.issue_action_command(trigger_id=tid)
                if self._trig_writer is not None:
                    self._trig_writer.writerow(
                        [
                            tid,
                            scan_idx,
                            f"{host_ts:.6f}",
                            sensor_ts_us,
                            f"{t_cmd:.6f}",
                            f"{lst.abs_height_mm:.3f}",
                            f"{lst.height_m:.6f}",
                            ret,
                        ]
                    )
                    if tid % 10 == 0 and self._trig_fp is not None:
                        try:
                            self._trig_fp.flush()
                        except Exception:
                            pass
        else:
            # Preview trigger while idle (pause preview triggers while recording is starting/stopping)
            if self._recording:
                return
            self._preview_scan_counter += 1
            if self._preview_scan_counter % divider == 0:
                self.cameras.issue_action_command(trigger_id=-1)

    def start_sensors(self) -> Dict[str, Any]:
        self.lidar.start_listening()
        self.lift.start_monitoring()
        if self.simulate:
            if self._sim_lidar is None:
                self._sim_lidar = SimulatedLidarSender(
                    target_ip="127.0.0.1",
                    target_port=int(self.cfg["lidar"].get("data_port", 2368)),
                    rpm=float(self.cfg["lidar"].get("rpm_expected", 600)),
                )
            self._sim_lidar.start()
            self._log("[模拟模式] 已启动模拟 Velodyne HDL-32E UDP 数据流")

        cams_found = self.cameras.discover()
        cams_connected = self.cameras.connect_all()
        return {
            "cameras_discovered": len(cams_found),
            "cameras_connected": cams_connected,
            "lidar_port": self.lidar.data_port,
        }

    def stop_sensors(self) -> None:
        if self._recording:
            self.stop_recording()
        if self._sim_lidar is not None:
            self._sim_lidar.stop()
            self._sim_lidar = None
        self.cameras.close_all()
        self.lidar.stop_listening()
        self.lift.stop_monitoring()

    def start_recording(self, session_tag: str = "") -> Path:
        with self._rec_op_lock:
            if self._recording:
                raise RuntimeError("当前已在录制中")

            now_dt = datetime.now()
            stamp = now_dt.strftime("%Y%m%d_%H%M%S")
            safe_tag = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in session_tag.strip())
            folder_name = f"{stamp}_{safe_tag}" if safe_tag else stamp
            session_dir = Path(self.cfg["project_root"]) / folder_name
            raw_dir = session_dir / "raw"
            (session_dir / "lidar").mkdir(parents=True, exist_ok=True)
            (session_dir / "CAM").mkdir(parents=True, exist_ok=True)
            raw_dir.mkdir(parents=True, exist_ok=True)

            pcap_name = f"{stamp}_Velodyne-HDL-32E.pcap"
            pcap_path = raw_dir / pcap_name
            lidar_csv = raw_dir / "lidar_scans.csv"
            lift_csv = raw_dir / "lift_height.csv"
            triggers_csv = raw_dir / "triggers.csv"

            trig_fp = triggers_csv.open("w", newline="", encoding="utf-8")
            trig_writer = csv.writer(trig_fp)
            trig_writer.writerow(
                [
                    "trigger_id",
                    "lidar_scan_idx",
                    "lidar_host_ts",
                    "lidar_sensor_ts_us",
                    "trigger_host_ts",
                    "abs_height_mm",
                    "delta_h_m",
                    "action_ret",
                ]
            )
            with self._trig_lock:
                self._trig_fp = trig_fp
                self._trig_writer = trig_writer
                self._trig_counter = 0
                self._trig_armed = False

            try:
                # Atomic start gate: wait briefly to drain any in-flight preview frame before arming trigger_id=0
                self._recording = True
                if str(self.sync_cfg.get("mode", "lidar_action")).lower() == "lidar_action":
                    time.sleep(0.35)

                start_gate = threading.Event()
                self.lidar.start_recording(pcap_path, scan_csv_path=lidar_csv, start_gate=start_gate)
                cam_dirs = self.cameras.start_recording_all(raw_dir, start_gate=start_gate)

                self._session_t0 = time.time()
                self.lift.start_recording(lift_csv, session_t0=self._session_t0)
                start_gate.set()
                with self._trig_lock:
                    self._trig_armed = True
                self._current_session_dir = session_dir
            except Exception:
                # Clean rollback if startup fails so coordinator never gets stuck in recording state!
                with self._trig_lock:
                    self._trig_armed = False
                    if self._trig_fp is not None:
                        try:
                            self._trig_fp.close()
                        except Exception:
                            pass
                    self._trig_fp = None
                    self._trig_writer = None
                try:
                    self.lidar.stop_recording()
                except Exception:
                    pass
                try:
                    self.cameras.stop_recording_all()
                except Exception:
                    pass
                try:
                    self.lift.stop_recording()
                except Exception:
                    pass
                self._recording = False
                raise

            self._session_meta = {
                "session_name": folder_name,
                "simulate_mode": self.simulate,
                "start_iso": datetime.fromtimestamp(self._session_t0).isoformat(),
                "start_host_ts": self._session_t0,
                "raw_dir": "raw",
                "lidar_dir": "lidar",
                "cam_dir": "CAM",
                "pcap_file": f"raw/{pcap_name}",
                "lidar_scans_csv": "raw/lidar_scans.csv",
                "triggers_csv": "raw/triggers.csv",
                "lift_height_csv": "raw/lift_height.csv",
                "camera_dirs": {sn: f"raw/{p.name}" for sn, p in cam_dirs.items()},
                "bandwidth_budget": self.get_bandwidth_budget(),
                "sync_config": self.sync_cfg,
                "lidar_config": self.cfg["lidar"],
                "camera_config": self.cfg["cameras"],
                "lift_config": self.cfg["lift"],
            }
            (session_dir / "session_meta.json").write_text(
                json.dumps(self._session_meta, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            self._log(
                f"[同步采集] 已开始录制 (同步模式={self.sync_cfg.get('mode')}, 雷达分频=1/{self.sync_cfg.get('lidar_scan_divider')}) -> {session_dir}"
            )
            return session_dir

    def stop_recording(self) -> Optional[Path]:
        with self._rec_op_lock:
            if not self._recording:
                return None
            # 1. Disarm new hardware triggers FIRST, then drain all 6 cameras' final triggered frame!
            with self._trig_lock:
                self._trig_armed = False
            if str(self.sync_cfg.get("mode", "lidar_action")).lower() == "lidar_action":
                time.sleep(0.45)

            t_end = time.time()
            self.lidar.stop_recording()
            cam_videos = self.cameras.stop_recording_all()
            self.lift.stop_recording()

            with self._trig_lock:
                if self._trig_fp is not None:
                    try:
                        self._trig_fp.flush()
                        self._trig_fp.close()
                    except Exception:
                        pass
                self._trig_fp = None
                self._trig_writer = None

            self._recording = False
            sdir = self._current_session_dir
            if sdir is not None:
                lstat = self.lidar.get_stats()
                cstats = [s.__dict__ for s in self.cameras.get_all_stats()]
                self._session_meta.update(
                    {
                        "end_iso": datetime.fromtimestamp(t_end).isoformat(),
                        "end_host_ts": t_end,
                        "duration_sec": round(t_end - self._session_t0, 3),
                        "total_action_triggers": self._trig_counter,
                        "lidar_summary": {
                            "recorded_packets": lstat.recorded_packets,
                            "recorded_scans": lstat.recorded_scans,
                            "recorded_bytes": lstat.recorded_bytes,
                            "active_rings": lstat.active_rings,
                            "source_ip": lstat.source_ip,
                        },
                        "camera_videos": {sn: (p.name if p else "") for sn, p in cam_videos.items()},
                        "camera_summaries": cstats,
                    }
                )
                (sdir / "session_meta.json").write_text(
                    json.dumps(self._session_meta, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                self._log(
                    f"[同步采集] 录制完成 ({self._session_meta['duration_sec']}s, 触发 {self._trig_counter} 组) -> {sdir}"
                )
            return sdir

    def capture_calibration_pair(self, lidar_burst_sec: float = 0.6) -> Dict[str, Any]:
        if self._recording:
            raise RuntimeError("请先停止当前录像再执行静态标定抓拍")

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        snap_dir = Path(self.cfg["project_root"]) / "calib_snapshots" / stamp
        lidar_dir = snap_dir / "lidar"
        cam_dir = snap_dir / "CAM"
        raw_dir = snap_dir / "raw"
        lidar_dir.mkdir(parents=True, exist_ok=True)
        cam_dir.mkdir(parents=True, exist_ok=True)
        raw_dir.mkdir(parents=True, exist_ok=True)

        pcap_path = raw_dir / f"{stamp}_Velodyne-HDL-32E.pcap"
        gate = threading.Event()
        self.lidar.start_recording(pcap_path, start_gate=gate)
        gate.set()

        cam_res = self.cameras.capture_snapshots_all(cam_dir, filename_stem=stamp)
        time.sleep(max(0.25, lidar_burst_sec))
        self.lidar.stop_recording()

        ply_path = lidar_dir / f"{stamp}.ply"
        ply_pts = 0
        try:
            scans = decode_pcap_scans(pcap_path, max_scans=3)
            if scans:
                _, pts = scans[len(scans) // 2]
                ply_pts = write_binary_ply(ply_path, pts)
        except Exception as exc:
            self._log(f"[标定抓拍] PCAP 转 PLY 警告: {exc}")

        meta = {
            "timestamp": stamp,
            "lift_state": self.lift.get_state().__dict__,
            "pcap_path": str(pcap_path),
            "ply_path": str(ply_path) if ply_pts > 0 else "",
            "ply_points": ply_pts,
            "cameras": {sn: {"ok": ok, "path": p, "host_ts": ts} for sn, (ok, p, ts) in cam_res.items()},
        }
        (snap_dir / "calib_pair_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        ok_cams = sum(1 for ok, _, _ in cam_res.values() if ok)
        self._log(f"[标定抓拍] 完成: {ok_cams} 路图像 + 点云 ({ply_pts} 点) -> {snap_dir}")
        return meta
