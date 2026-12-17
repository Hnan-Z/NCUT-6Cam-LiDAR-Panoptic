# -*- coding: utf-8 -*-
"""Headless CLI runner for synchronized acquisition, diagnostics, and Stage-2 PLY/JPG export."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from config_loader import load_config
from exporter import export_synchronized_session
from network_diag import format_report, run_diagnostics
from sync_coordinator import AcquisitionCoordinator


def main() -> int:
    parser = argparse.ArgumentParser(description="Velodyne HDL-32E + 6x Hikrobot MVS CLI Acquisition Tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_diag = sub.add_parser("diag", help="Run network, Velodyne UDP, and MVS camera diagnostics")
    p_diag.add_argument("--config", default=None)

    p_rec = sub.add_parser("record", help="Record synchronized LiDAR PCAP + 6-camera AVI + timestamps")
    p_rec.add_argument("--config", default=None)
    p_rec.add_argument("--duration", type=float, default=10.0, help="Recording duration in seconds")
    p_rec.add_argument("--tag", default="", help="Optional session suffix (empty = pure timestamp)")
    p_rec.add_argument("--simulate", action="store_true", help="Use offline simulated sensors")
    p_rec.add_argument("--auto-export", action="store_true", help="Export synchronized PLY + JPG after recording")

    p_exp = sub.add_parser("export", help="Export an existing session to binary PLY + aligned JPG")
    p_exp.add_argument("--session", required=True, help="Path to recorded session directory")
    p_exp.add_argument("--out", default=None, help="Output processed_data directory")
    p_exp.add_argument("--stride", type=int, default=1, help="LiDAR scan stride")
    p_exp.add_argument("--max-dt-ms", type=float, default=250.0, help="Max camera-lidar timestamp offset (ms)")

    args = parser.parse_args()

    if args.cmd == "diag":
        cfg = load_config(args.config)
        rep = run_diagnostics(
            mvs_sdk_path=cfg.get("mvs_sdk_path"),
            lidar_bind_ip=cfg["lidar"].get("bind_ip", "0.0.0.0"),
            lidar_port=int(cfg["lidar"].get("data_port", 2368)),
        )
        print(format_report(rep))
        return 0

    if args.cmd == "record":
        cfg = load_config(args.config)
        coord = AcquisitionCoordinator(cfg, simulate=args.simulate, log_cb=print)
        try:
            res = coord.start_sensors()
            print(f"已连接相机: {res['cameras_connected']}/{res['cameras_discovered']}, LiDAR 端口: {res['lidar_port']}")
            time.sleep(0.5)
            sdir = coord.start_recording(session_tag=args.tag)
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < args.duration:
                time.sleep(0.5)
                lst = coord.lidar.get_stats()
                csts = coord.cameras.get_all_stats()
                cam_sum = ", ".join(f"{c.slot}:{c.recorded_frames}f" for c in csts)
                print(
                    f"  t={time.perf_counter()-t0:5.1f}s | LiDAR={lst.recorded_packets}pkts/{lst.recorded_scans}scans | {cam_sum}"
                )
            coord.stop_recording()
            if args.auto_export:
                export_synchronized_session(sdir, output_root=sdir, log_cb=print)
            print(f"采集完成，数据目录: {sdir}")
            return 0
        finally:
            coord.stop_sensors()

    if args.cmd == "export":
        sdir = Path(args.session)
        out_dir = Path(args.out) if args.out else sdir
        export_synchronized_session(
            sdir,
            output_root=out_dir,
            scan_stride=args.stride,
            max_time_diff_ms=args.max_dt_ms,
            log_cb=print,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
