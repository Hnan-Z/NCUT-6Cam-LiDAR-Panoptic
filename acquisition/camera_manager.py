# -*- coding: utf-8 -*-
"""Hikrobot MVS multi-camera manager with GigE bandwidth pacing, IEEE 1588 PTP, and Action1 hardware trigger."""

from __future__ import annotations

import csv
import ipaddress
import os
import sys
import threading
import time
from ctypes import POINTER, byref, c_ubyte, cast, create_string_buffer, memset, sizeof
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from network_diag import MvsCameraInfo, find_mvs_import_dir


def _save_jpg_unicode(path: Path, bgr: np.ndarray, quality: int = 95) -> bool:
    """Unicode/Chinese-path-safe JPEG writer on Windows (avoids cv2.imwrite ASCII bug)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return False
    enc.tofile(str(path))
    return path.exists()


def _ip_to_int(ip_str: str) -> int:
    a, b, c, d = (int(x) for x in ip_str.split("."))
    return (a << 24) | (b << 16) | (c << 8) | d


def _int_to_ip(val: int) -> str:
    return f"{(val >> 24) & 0xFF}.{(val >> 16) & 0xFF}.{(val >> 8) & 0xFF}.{val & 0xFF}"


def compute_bandwidth_budget(
    num_cameras: int = 6,
    fps: float = 2.0,
    width: int = 3072,
    height: int = 2048,
    bytes_per_pixel: int = 1,  # BayerRG8 = 1 B/px
    lidar_mbps: float = 18.1,
    nic_link_mbps: float = 1000.0,
    packet_size: int = 4068,
) -> Dict[str, Any]:
    """Compute exact GigE bandwidth budget and recommended GevSCPD (100 MHz ticks) for N cameras + HDL-32E."""
    n = max(1, int(num_cameras))
    frame_bytes = width * height * bytes_per_pixel
    per_cam_mbps = (frame_bytes * 8.0 * fps) / 1e6
    cams_total_mbps = per_cam_mbps * n
    # ~4% Ethernet/IP/UDP/GVSP header overhead
    wire_total_mbps = cams_total_mbps * 1.04 + lidar_mbps
    usable_ceiling = nic_link_mbps * 0.85  # safe zero-loss ceiling on Gigabit/USB3 NIC
    util_pct = (wire_total_mbps / max(nic_link_mbps, 1.0)) * 100.0
    max_safe_fps = max(0.2, (usable_ceiling - lidar_mbps) / (n * (frame_bytes * 8.0 * 1.04 / 1e6)))

    # Compute GevSCPD (ticks @ 100 MHz = 10 ns/tick) so all N cameras interleave smoothly
    # Wire time of one packet at nic_link_mbps:
    pkt_wire_us = (packet_size * 8.0) / max(nic_link_mbps, 100.0)
    # Target per-camera wire share: 1 / (N + 1.5) of link
    target_pkt_period_us = pkt_wire_us * (n + 1.5)
    gap_us = max(400.0 / 100.0, target_pkt_period_us - pkt_wire_us)
    rec_scpd_ticks = int(round(gap_us * 100.0))  # 1 us = 100 ticks at 100 MHz
    # Also ensure a single frame finishes within 0.90 / fps so next trigger never overlaps
    pkts_per_frame = max(1.0, frame_bytes / max(packet_size - 36, 512))
    max_scpd_for_fps = int(max(400, ((0.88 / max(fps, 0.2)) * 1e6 / pkts_per_frame - pkt_wire_us) * 100.0))
    if n >= 2:
        rec_scpd_ticks = min(rec_scpd_ticks, max_scpd_for_fps)
        rec_scpd_ticks = max(400, rec_scpd_ticks)
    else:
        rec_scpd_ticks = 400

    if wire_total_mbps <= nic_link_mbps * 0.80:
        level = "OK"
    elif wire_total_mbps <= nic_link_mbps * 0.90:
        level = "WARN"
    else:
        level = "OVERLOAD"

    return {
        "num_cameras": n,
        "fps": fps,
        "frame_mb": frame_bytes / (1024 * 1024),
        "cams_mbps": round(cams_total_mbps, 1),
        "lidar_mbps": round(lidar_mbps, 1),
        "wire_total_mbps": round(wire_total_mbps, 1),
        "nic_link_mbps": round(nic_link_mbps, 1),
        "utilization_pct": round(util_pct, 1),
        "max_safe_fps": round(max_safe_fps, 2),
        "recommended_scpd": rec_scpd_ticks,
        "level": level,
    }


@dataclass
class CameraStats:
    slot: str
    model: str
    serial: str
    ip: str
    connected: bool = False
    grabbing: bool = False
    recording: bool = False
    width: int = 0
    height: int = 0
    fps: float = 0.0
    total_frames: int = 0
    recorded_frames: int = 0
    lost_packets: int = 0
    ptp_status: str = "Disabled"
    sharpness: float = 0.0
    last_dev_ts: int = 0
    last_error: str = ""
    video_path: str = ""


class _MvsCameraWorker:
    """Handles one Hikrobot MVS camera: open, PTP, Action1/Line0/Continuous, record, preview, snapshot."""

    def __init__(
        self,
        mvs_mod: Any,
        dev_info: Any,
        cam_meta: MvsCameraInfo,
        slot_name: str,
        cam_cfg: Dict[str, Any],
        sync_cfg: Dict[str, Any],
        total_cam_count: int,
        log_cb: Callable[[str], None],
    ) -> None:
        self.mvs = mvs_mod
        self.dev_info = dev_info
        self.meta = cam_meta
        self.slot = slot_name
        self.cfg = cam_cfg
        self.sync_cfg = sync_cfg
        self.total_cam_count = max(1, total_cam_count)
        self._log = log_cb

        self.cam = self.mvs.MvCamera()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._stats_lock = threading.Lock()
        self._stats = CameraStats(
            slot=slot_name,
            model=cam_meta.model or "MV-CB060-10GC-S",
            serial=cam_meta.serial,
            ip=cam_meta.current_ip or cam_meta.layer,
        )

        # Preview buffer (BGR numpy array)
        self._preview_lock = threading.Lock()
        self._preview_bgr: Optional[np.ndarray] = None
        self._last_preview_t = 0.0

        # Snapshot request
        self._snap_lock = threading.Lock()
        self._snap_target_path: Optional[Path] = None
        self._snap_done_evt = threading.Event()
        self._snap_result: Tuple[bool, str, float] = (False, "", 0.0)

        # Recording state
        self._rec_lock = threading.Lock()
        self._rec_active = False
        self._rec_backend = "mvs_avi"
        self._rec_started_sdk = False
        self._rec_start_gate: Optional[threading.Event] = None
        self._rec_dir: Optional[Path] = None
        self._rec_video_path: Optional[Path] = None
        self._rec_csv_fp = None
        self._rec_csv_writer = None
        self._rec_cv_writer: Optional[cv2.VideoWriter] = None
        self._rec_frame_idx = 0
        self._rec_fps = self._effective_fps()
        self._rec_bitrate = int(cam_cfg.get("avi_bitrate_kbps", 8192))
        self._last_trigger_id_ref: Callable[[], int] = lambda: -1

        self._cvt_buf = None
        self._cvt_buf_size = 0
        self._hb_buf = None
        self._hb_buf_size = 0
        self._optimal_pkt_size = 4068

    def _effective_fps(self) -> float:
        mode = str(self.sync_cfg.get("mode", "lidar_action")).lower()
        if mode == "lidar_action":
            div = max(1, int(self.sync_cfg.get("lidar_scan_divider", 5)))
            return 10.0 / float(div)
        return float(self.cfg.get("target_fps", 2.0))

    def set_trigger_id_provider(self, fn: Callable[[], int]) -> None:
        self._last_trigger_id_ref = fn

    def open_and_configure(self) -> bool:
        mvs = self.mvs
        ret = self.cam.MV_CC_CreateHandle(self.dev_info)
        if ret != 0:
            self._set_error(f"CreateHandle 失败 0x{ret:08x}")
            return False

        ret = self.cam.MV_CC_OpenDevice(mvs.MV_ACCESS_Exclusive, 0)
        if ret != 0:
            self.cam.MV_CC_DestroyHandle()
            self._set_error(f"OpenDevice 失败 0x{ret:08x}")
            return False

        if self.dev_info.nTLayerType == mvs.MV_GIGE_DEVICE:
            pkt_size = int(self.cam.MV_CC_GetOptimalPacketSize())
            if pkt_size > 0:
                self._optimal_pkt_size = pkt_size
                self.cam.MV_CC_SetIntValue("GevSCPSPacketSize", pkt_size)
            if bool(self.cfg.get("enable_resend", True)):
                self.cam.MV_GIGE_SetResend(
                    1,
                    int(self.cfg.get("max_resend_percent", 100)),
                    int(self.cfg.get("resend_timeout_ms", 50)),
                )

        try:
            self.cam.MV_CC_SetImageNodeNum(10)
        except Exception:
            pass

        self.apply_parameters(self.cfg, self.sync_cfg)

        with self._stats_lock:
            self._stats.connected = True
            self._stats.last_error = ""
        self._log(
            f"[相机 {self.slot}] 已连接 {self.meta.model} ({self.meta.serial}) IP={self.meta.current_ip} MTU={self._optimal_pkt_size}"
        )
        return True

    def query_ptp_status(self) -> str:
        if not self._stats.connected:
            return "Offline"
        try:
            st = self.mvs.MVCC_ENUMVALUE()
            if self.cam.MV_CC_GetEnumValue("GevIEEE1588Status", st) != 0:
                return "N/A"
            sym = self.mvs.MVCC_ENUMENTRY()
            sym.nValue = st.nCurValue
            if self.cam.MV_CC_GetEnumEntrySymbolic("GevIEEE1588Status", sym) == 0:
                s = bytes(sym.chSymbolic).split(b"\x00")[0].decode("utf-8", "ignore")
                with self._stats_lock:
                    self._stats.ptp_status = s
                return s
        except Exception:
            pass
        return "N/A"

    def apply_parameters(self, cam_cfg: Dict[str, Any], sync_cfg: Optional[Dict[str, Any]] = None) -> None:
        self.cfg = cam_cfg
        if sync_cfg is not None:
            self.sync_cfg = sync_cfg
        self._rec_fps = self._effective_fps()
        self._rec_bitrate = int(cam_cfg.get("avi_bitrate_kbps", 8192))

        try:
            # 1. GigE Inter-Packet Delay (GevSCPD) for multi-camera bandwidth pacing
            if self.dev_info.nTLayerType == self.mvs.MV_GIGE_DEVICE:
                if bool(cam_cfg.get("auto_gige_packet_delay", True)):
                    budget = compute_bandwidth_budget(
                        num_cameras=self.total_cam_count,
                        fps=self._rec_fps,
                        nic_link_mbps=float(cam_cfg.get("nic_link_mbps", 1000)),
                        packet_size=self._optimal_pkt_size,
                    )
                    scpd = int(budget["recommended_scpd"])
                else:
                    scpd = int(cam_cfg.get("gige_packet_delay", 20000))
                self.cam.MV_CC_SetIntValue("GevSCPD", max(0, scpd))

            # 2. IEEE 1588 PTP hardware clock sync
            enable_ptp = bool(self.sync_cfg.get("enable_ptp", True))
            self.cam.MV_CC_SetBoolValue("GevIEEE1588", enable_ptp)

            # 3. Trigger / Sync mode
            mode = str(self.sync_cfg.get("mode", "lidar_action")).lower()
            if mode == "lidar_action":
                # CRITICAL: disable frame-rate limiter & cap auto-exposure so hardware triggers up to 5Hz never drop!
                self.cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", False)
                self.cam.MV_CC_SetIntValue("AutoExposureTimeUpperLimit", int(cam_cfg.get("auto_exposure_max_us", 60000)))
                self.cam.MV_CC_SetEnumValueByString("TriggerMode", "On")
                self.cam.MV_CC_SetEnumValueByString("TriggerSource", "Action1")
                self.cam.MV_CC_SetIntValue("ActionSelector", 0)
                self.cam.MV_CC_SetIntValue("ActionDeviceKey", int(self.sync_cfg.get("action_device_key", 1)))
                self.cam.MV_CC_SetIntValue("ActionGroupKey", int(self.sync_cfg.get("action_group_key", 1)))
                self.cam.MV_CC_SetIntValue("ActionGroupMask", int(self.sync_cfg.get("action_group_mask", 1)))
                self.cam.MV_CC_SetFloatValue("TriggerDelay", 0.0)
            elif mode == "external_line0":
                self.cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", False)
                self.cam.MV_CC_SetIntValue("AutoExposureTimeUpperLimit", int(cam_cfg.get("auto_exposure_max_us", 60000)))
                self.cam.MV_CC_SetEnumValueByString("TriggerMode", "On")
                self.cam.MV_CC_SetEnumValueByString("TriggerSource", "Line0")
                self.cam.MV_CC_SetFloatValue("TriggerDelay", 0.0)
            else:
                self.cam.MV_CC_SetEnumValueByString("TriggerMode", "Off")
                self.cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
                self.cam.MV_CC_SetFloatValue("AcquisitionFrameRate", float(cam_cfg.get("target_fps", 2.0)))

            # 4. Exposure, Gain, Brightness Target, sRGB Gamma & Auto White Balance
            exp_auto = str(cam_cfg.get("exposure_auto", "Continuous"))
            self.cam.MV_CC_SetEnumValueByString("ExposureAuto", exp_auto)
            if exp_auto.lower() == "off":
                self.cam.MV_CC_SetFloatValue("ExposureTime", float(cam_cfg.get("exposure_time_us", 15000.0)))
            else:
                try:
                    self.cam.MV_CC_SetIntValue("AutoExposureTimeUpperLimit", int(cam_cfg.get("auto_exposure_max_us", 60000)))
                    self.cam.MV_CC_SetIntValue("Brightness", int(cam_cfg.get("target_brightness", 70)))
                except Exception:
                    pass

            gain_auto = str(cam_cfg.get("gain_auto", "Continuous"))
            self.cam.MV_CC_SetEnumValueByString("GainAuto", gain_auto)
            if gain_auto.lower() == "off":
                self.cam.MV_CC_SetFloatValue("Gain", float(cam_cfg.get("gain_db", 0.0)))
            else:
                try:
                    self.cam.MV_CC_SetFloatValue("AutoGainUpperLimit", float(cam_cfg.get("auto_gain_max_db", 12.0)))
                except Exception:
                    pass

            try:
                gamma_en = bool(cam_cfg.get("gamma_enable", True))
                self.cam.MV_CC_SetBoolValue("GammaEnable", gamma_en)
                if gamma_en:
                    self.cam.MV_CC_SetEnumValueByString("GammaSelector", str(cam_cfg.get("gamma_selector", "sRGB")))
            except Exception:
                pass

            awb = str(cam_cfg.get("balance_white_auto", "Continuous"))
            try:
                self.cam.MV_CC_SetEnumValueByString("BalanceWhiteAuto", awb)
            except Exception:
                pass
        except Exception as exc:
            self._log(f"[相机 {self.slot}] 参数配置警告: {exc}")

    def start_grabbing(self) -> bool:
        if self._thread and self._thread.is_alive():
            return True
        ret = self.cam.MV_CC_StartGrabbing()
        if ret != 0:
            self._set_error(f"StartGrabbing 失败 0x{ret:08x}")
            return False
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._grab_loop, name=f"CamGrab-{self.meta.serial}", daemon=True)
        self._thread.start()
        with self._stats_lock:
            self._stats.grabbing = True
        return True

    def stop_grabbing(self) -> None:
        self.stop_recording()
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        try:
            self.cam.MV_CC_StopGrabbing()
        except Exception:
            pass
        with self._stats_lock:
            self._stats.grabbing = False

    def close(self) -> None:
        self.stop_grabbing()
        # Restore free-run Continuous mode before releasing so Hikrobot MVS shows live video immediately
        try:
            self.cam.MV_CC_SetEnumValueByString("TriggerMode", "Off")
            self.cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
            self.cam.MV_CC_SetFloatValue("AcquisitionFrameRate", 4.0)
        except Exception:
            pass
        try:
            self.cam.MV_CC_CloseDevice()
        except Exception:
            pass
        try:
            self.cam.MV_CC_DestroyHandle()
        except Exception:
            pass
        with self._stats_lock:
            self._stats.connected = False
            self._stats.grabbing = False
            self._stats.recording = False

    def start_recording(self, session_dir: Path, start_gate: Optional[threading.Event] = None) -> Path:
        folder_name = f"{self.meta.model or 'MV-CB060-10GC-S'}({self.meta.serial})"
        cam_dir = session_dir / folder_name
        cam_dir.mkdir(parents=True, exist_ok=True)
        csv_path = cam_dir / "frame_timestamps.csv"
        csv_fp = csv_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_fp)
        csv_writer.writerow(
            [
                "frame_idx",
                "trigger_id",
                "host_ts",
                "mono_ts",
                "dev_frame_num",
                "dev_timestamp_ticks",
                "ptp_status",
                "width",
                "height",
                "lost_packets",
            ]
        )

        with self._rec_lock:
            self._rec_dir = cam_dir
            self._rec_video_path = None
            self._rec_backend = str(self.cfg.get("record_backend", "mvs_avi"))
            self._rec_started_sdk = False
            self._rec_cv_writer = None
            self._rec_csv_fp = csv_fp
            self._rec_csv_writer = csv_writer
            self._rec_frame_idx = 0
            self._rec_fps = self._effective_fps()
            self._rec_start_gate = start_gate
            self._rec_active = True

        with self._stats_lock:
            self._stats.recording = True
            self._stats.recorded_frames = 0
            self._stats.lost_packets = 0
            self._stats.video_path = str(cam_dir)
        return cam_dir

    def stop_recording(self) -> Optional[Path]:
        with self._rec_lock:
            was_active = self._rec_active
            self._rec_active = False
            started_sdk = self._rec_started_sdk
            self._rec_started_sdk = False
            cv_writer = self._rec_cv_writer
            self._rec_cv_writer = None
            csv_fp = self._rec_csv_fp
            self._rec_csv_fp = None
            self._rec_csv_writer = None
            video_path = self._rec_video_path
            self._rec_start_gate = None

        if started_sdk:
            try:
                self.cam.MV_CC_StopRecord()
            except Exception:
                pass
        if cv_writer is not None:
            try:
                cv_writer.release()
            except Exception:
                pass
        if csv_fp is not None:
            try:
                csv_fp.flush()
                csv_fp.close()
            except Exception:
                pass
        with self._stats_lock:
            self._stats.recording = False
        if was_active and video_path:
            self._log(
                f"[相机 {self.slot}] 录像已保存: {video_path.name} ({self._stats.recorded_frames} 帧, 丢包={self._stats.lost_packets})"
            )
        return video_path

    def capture_snapshot(self, out_path: Path, timeout_sec: float = 3.0) -> Tuple[bool, str, float]:
        with self._snap_lock:
            self._snap_target_path = Path(out_path)
            self._snap_done_evt.clear()
        ok = self._snap_done_evt.wait(timeout=timeout_sec)
        if not ok:
            with self._snap_lock:
                self._snap_target_path = None
            return False, "等待帧超时", 0.0
        return self._snap_result

    def get_preview_bgr(self) -> Optional[np.ndarray]:
        with self._preview_lock:
            return None if self._preview_bgr is None else self._preview_bgr.copy()

    def get_stats(self) -> CameraStats:
        with self._stats_lock:
            return CameraStats(**self._stats.__dict__)

    def _set_error(self, msg: str) -> None:
        with self._stats_lock:
            self._stats.last_error = msg
        self._log(f"[相机 {self.slot}][错误] {msg}")

    def _decode_hb_if_needed(self, frame_out: Any) -> Tuple[Any, int, int, int, int]:
        """Auto-decode Hikrobot High-Bandwidth (HB) compressed frames (e.g. 0x81080009 HB_BayerRG8).

        Returns (data_ptr, data_len, pixel_type, width, height).
        """
        mvs = self.mvs
        info = frame_out.stFrameInfo
        w, h = int(info.nWidth), int(info.nHeight)
        pt = int(info.enPixelType)
        if (pt & 0x80000000) == 0:
            return frame_out.pBufAddr, int(info.nFrameLen), pt, w, h

        need_size = w * h * 2
        if self._hb_buf is None or self._hb_buf_size < need_size:
            self._hb_buf = (c_ubyte * need_size)()
            self._hb_buf_size = need_size

        hb = mvs.MV_CC_HB_DECODE_PARAM()
        memset(byref(hb), 0, sizeof(hb))
        hb.pSrcBuf = frame_out.pBufAddr
        hb.nSrcLen = info.nFrameLen
        hb.pDstBuf = cast(self._hb_buf, POINTER(c_ubyte))
        hb.nDstBufSize = self._hb_buf_size
        ret = self.cam.MV_CC_HBDecode(hb)
        if ret != 0:
            return frame_out.pBufAddr, int(info.nFrameLen), pt, w, h
        return (
            cast(self._hb_buf, POINTER(c_ubyte)),
            int(hb.nDstBufLen),
            int(hb.enDstPixelType),
            int(hb.nWidth),
            int(hb.nHeight),
        )

    def _convert_to_bgr(self, data_ptr: Any, data_len: int, pixel_type: int, w: int, h: int) -> Optional[np.ndarray]:
        mvs = self.mvs
        need_size = w * h * 3
        if self._cvt_buf is None or self._cvt_buf_size < need_size:
            self._cvt_buf = (c_ubyte * need_size)()
            self._cvt_buf_size = need_size

        cvt = mvs.MV_CC_PIXEL_CONVERT_PARAM_EX()
        memset(byref(cvt), 0, sizeof(cvt))
        cvt.nWidth = w
        cvt.nHeight = h
        cvt.enSrcPixelType = pixel_type
        cvt.pSrcData = data_ptr
        cvt.nSrcDataLen = data_len
        cvt.enDstPixelType = mvs.PixelType_Gvsp_BGR8_Packed
        cvt.pDstBuffer = cast(self._cvt_buf, POINTER(c_ubyte))
        cvt.nDstBufferSize = self._cvt_buf_size

        ret = self.cam.MV_CC_ConvertPixelTypeEx(cvt)
        if ret != 0:
            return None
        arr = np.ctypeslib.as_array(self._cvt_buf, shape=(need_size,))
        return arr[:need_size].reshape((h, w, 3)).copy()

    def _ensure_recorder_initialized(
        self, data_ptr: Any, data_len: int, pixel_type: int, w: int, h: int, host_ts: float
    ) -> Tuple[bool, Optional[np.ndarray]]:
        mvs = self.mvs
        dt_str = datetime.fromtimestamp(host_ts).strftime("%Y%m%d%H%M%S%f")[:-3]
        video_path = self._rec_dir / f"Video_{dt_str}.avi"
        self._rec_video_path = video_path
        with self._stats_lock:
            self._stats.video_path = str(video_path)

        if self._rec_backend == "mvs_avi":
            rec_param = mvs.MV_CC_RECORD_PARAM()
            memset(byref(rec_param), 0, sizeof(rec_param))
            rec_param.enPixelType = pixel_type
            rec_param.nWidth = w
            rec_param.nHeight = h
            rec_param.fFrameRate = max(1.0, float(self._rec_fps))
            rec_param.nBitRate = max(512, min(16384, int(self._rec_bitrate)))
            rec_param.enRecordFmtType = mvs.MV_FormatType_AVI
            # Hikrobot Win64 C DLL expects ANSI/MBCS path on Windows (handles Chinese paths like D:\交通场景数据采集!)
            path_enc = "mbcs" if os.name == "nt" else "utf-8"
            rec_param.strFilePath = str(video_path).encode(path_enc, errors="ignore")
            ret = self.cam.MV_CC_StartRecord(rec_param)
            if ret == 0:
                self._rec_started_sdk = True
                self._log(f"[相机 {self.slot}] MVS原生录像已启动 ({self._rec_fps:.1f} FPS) -> {video_path.name}")
                return True, None
            self._log(f"[相机 {self.slot}] MVS原生录像失败(0x{ret:08x})，回退 OpenCV MJPG")
            self._rec_backend = "opencv_avi"

        bgr = self._convert_to_bgr(data_ptr, data_len, pixel_type, w, h)
        if bgr is None:
            return False, None
        fourcc = cv2.VideoWriter_fourcc(*str(self.cfg.get("opencv_fourcc", "MJPG"))[:4])
        writer = cv2.VideoWriter(str(video_path), fourcc, max(1.0, float(self._rec_fps)), (w, h))
        if not writer.isOpened():
            self._set_error(f"无法打开 OpenCV VideoWriter: {video_path}")
            return False, None
        self._rec_cv_writer = writer
        return True, bgr

    def _grab_loop(self) -> None:
        mvs = self.mvs
        frame_out = mvs.MV_FRAME_OUT()
        memset(byref(frame_out), 0, sizeof(frame_out))

        win_t0 = time.perf_counter()
        win_frames = 0
        last_ptp_poll = 0.0
        preview_interval = 1.0 / max(0.5, float(self.cfg.get("preview_fps", 2.5)))
        preview_max_w = int(self.cfg.get("preview_max_width", 640))

        while not self._stop_evt.is_set():
            now_m = time.perf_counter()
            if (now_m - last_ptp_poll) >= 2.0:
                last_ptp_poll = now_m
                self.query_ptp_status()

            ret = self.cam.MV_CC_GetImageBuffer(frame_out, 300)
            if ret != 0:
                continue

            host_ts = time.time()
            mono_ts = time.perf_counter()
            info = frame_out.stFrameInfo
            w, h = int(info.nWidth), int(info.nHeight)
            dev_ticks = (int(info.nDevTimeStampHigh) << 32) | int(info.nDevTimeStampLow)
            lost_pkts = int(info.nLostPacket)
            trig_id = self._last_trigger_id_ref()
            ptp_st = self._stats.ptp_status
            win_frames += 1

            bgr_cached: Optional[np.ndarray] = None
            try:
                # Decode Hikrobot HB lossless frame (0x81080009 -> 0x01080009 BayerRG8) once per frame
                dec_ptr, dec_len, dec_pt, w, h = self._decode_hb_if_needed(frame_out)

                # 1. Recording path
                with self._rec_lock:
                    mode_now = str(self.sync_cfg.get("mode", "lidar_action")).lower()
                    # In lidar_action mode, ignore any stale pre-recording preview frame (trig_id < 0)
                    trig_ready = (trig_id >= 0) if mode_now == "lidar_action" else True
                    if self._rec_active and trig_ready and (self._rec_start_gate is None or self._rec_start_gate.is_set()):
                        if not self._rec_started_sdk and self._rec_cv_writer is None:
                            ok, bgr_cached = self._ensure_recorder_initialized(dec_ptr, dec_len, dec_pt, w, h, host_ts)
                            if not ok:
                                self._rec_active = False

                        if self._rec_started_sdk:
                            in_frame = mvs.MV_CC_INPUT_FRAME_INFO()
                            memset(byref(in_frame), 0, sizeof(in_frame))
                            in_frame.pData = dec_ptr
                            in_frame.nDataLen = dec_len
                            ret_in = self.cam.MV_CC_InputOneFrame(in_frame)
                            if ret_in == 0:
                                self._write_ts_row(trig_id, host_ts, mono_ts, info.nFrameNum, dev_ticks, ptp_st, w, h, lost_pkts)
                            else:
                                self._set_error(f"MV_CC_InputOneFrame 失败 0x{ret_in:08x}")
                        elif self._rec_cv_writer is not None:
                            if bgr_cached is None:
                                bgr_cached = self._convert_to_bgr(dec_ptr, dec_len, dec_pt, w, h)
                            if bgr_cached is not None:
                                self._rec_cv_writer.write(bgr_cached)
                                self._write_ts_row(trig_id, host_ts, mono_ts, info.nFrameNum, dev_ticks, ptp_st, w, h, lost_pkts)

                # 2. Snapshot path
                snap_path = None
                with self._snap_lock:
                    if self._snap_target_path is not None:
                        snap_path = self._snap_target_path
                        self._snap_target_path = None
                if snap_path is not None:
                    if bgr_cached is None:
                        bgr_cached = self._convert_to_bgr(dec_ptr, dec_len, dec_pt, w, h)
                    if bgr_cached is not None:
                        ok = _save_jpg_unicode(snap_path, bgr_cached, quality=95)
                        self._snap_result = (bool(ok), str(snap_path), host_ts)
                    else:
                        self._snap_result = (False, "像素格式转换失败", host_ts)
                    self._snap_done_evt.set()

                # 3. Throttled GUI preview path
                if (mono_ts - self._last_preview_t) >= preview_interval:
                    self._last_preview_t = mono_ts
                    if bgr_cached is None:
                        bgr_cached = self._convert_to_bgr(dec_ptr, dec_len, dec_pt, w, h)
                    if bgr_cached is not None:
                        if w > preview_max_w:
                            scale = preview_max_w / float(w)
                            prev = cv2.resize(bgr_cached, (preview_max_w, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
                        else:
                            prev = bgr_cached
                        # Compute center-crop Laplacian variance as real-time optical focus sharpness score
                        ph, pw = prev.shape[:2]
                        roi = prev[ph // 4 : (3 * ph) // 4, pw // 4 : (3 * pw) // 4]
                        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                        with self._stats_lock:
                            self._stats.sharpness = sharp
                        with self._preview_lock:
                            self._preview_bgr = prev
            except Exception as exc:
                self._set_error(f"取流处理异常: {exc}")
            finally:
                self.cam.MV_CC_FreeImageBuffer(frame_out)

            dt = mono_ts - win_t0
            with self._stats_lock:
                self._stats.width = w
                self._stats.height = h
                self._stats.total_frames += 1
                self._stats.lost_packets += lost_pkts
                self._stats.last_dev_ts = dev_ticks
                self._stats.recorded_frames = self._rec_frame_idx
                if dt >= 0.8:
                    self._stats.fps = win_frames / dt
                    win_t0 = mono_ts
                    win_frames = 0

    def _write_ts_row(
        self,
        trigger_id: int,
        host_ts: float,
        mono_ts: float,
        dev_frame_num: int,
        dev_ticks: int,
        ptp_status: str,
        w: int,
        h: int,
        lost_pkts: int,
    ) -> None:
        if self._rec_csv_writer is not None:
            self._rec_csv_writer.writerow(
                [
                    self._rec_frame_idx,
                    trigger_id,
                    f"{host_ts:.6f}",
                    f"{mono_ts:.6f}",
                    int(dev_frame_num),
                    int(dev_ticks),
                    ptp_status,
                    w,
                    h,
                    lost_pkts,
                ]
            )
        self._rec_frame_idx += 1
        if self._rec_frame_idx % 10 == 0 and self._rec_csv_fp is not None:
            try:
                self._rec_csv_fp.flush()
            except Exception:
                pass


class MultiCameraManager:
    """Manages discovery, auto subnet alignment, PTP, GigE Action1 hardware trigger, and recording."""

    def __init__(
        self,
        mvs_sdk_path: Optional[str],
        cam_cfg: Dict[str, Any],
        sync_cfg: Optional[Dict[str, Any]] = None,
        log_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.mvs_sdk_path = mvs_sdk_path
        self.cam_cfg = cam_cfg
        self.sync_cfg = sync_cfg or {}
        self._log = log_cb or (lambda msg: None)
        self._mvs = None
        self._sdk_initialized = False
        self._dev_list = None
        self._discovered: List[Tuple[MvsCameraInfo, Any]] = []
        self._workers: Dict[str, _MvsCameraWorker] = {}
        self._workers_lock = threading.Lock()
        self._host_net_ip_int: int = 0
        self._current_trigger_id: int = -1
        self._action_lock = threading.Lock()

    def _ensure_sdk(self) -> bool:
        if self._mvs is not None:
            return True
        mv_dir = find_mvs_import_dir(self.mvs_sdk_path)
        if not mv_dir:
            self._log("[MVS][错误] 未找到 MvImport SDK 目录")
            return False
        if str(mv_dir) not in sys.path:
            sys.path.insert(0, str(mv_dir))
        try:
            import MvCameraControl_class as mvs_mod

            self._mvs = mvs_mod
            if mvs_mod.MvCamera.MV_CC_Initialize() == 0:
                self._sdk_initialized = True
            return True
        except Exception as exc:
            self._log(f"[MVS][错误] 加载 MVS SDK 失败: {exc}")
            return False

    def _enum_once(self) -> Tuple[List[Tuple[MvsCameraInfo, Any]], Any]:
        mvs = self._mvs
        dev_list = mvs.MV_CC_DEVICE_INFO_LIST()
        ret = mvs.MvCamera.MV_CC_EnumDevices(mvs.MV_GIGE_DEVICE | mvs.MV_USB_DEVICE, dev_list)
        if ret != 0:
            self._log(f"[MVS][错误] 枚举相机失败 0x{ret:08x}")
            return [], dev_list

        items: List[Tuple[MvsCameraInfo, Any]] = []
        for i in range(dev_list.nDeviceNum):
            raw_info = cast(dev_list.pDeviceInfo[i], POINTER(mvs.MV_CC_DEVICE_INFO)).contents
            if raw_info.nTLayerType == mvs.MV_GIGE_DEVICE:
                g = raw_info.SpecialInfo.stGigEInfo
                model = bytes(g.chModelName).split(b"\x00")[0].decode("utf-8", "ignore").strip()
                serial = bytes(g.chSerialNumber).split(b"\x00")[0].decode("utf-8", "ignore").strip()
                uname = bytes(g.chUserDefinedName).split(b"\x00")[0].decode("utf-8", "ignore").strip()
                ip = _int_to_ip(g.nCurrentIp)
                mask = _int_to_ip(g.nCurrentSubNetMask)
                gw = _int_to_ip(g.nDefultGateWay)
                host_ip = _int_to_ip(g.nNetExport)
                subnet_ok = True
                try:
                    if mask and mask != "0.0.0.0" and host_ip != "0.0.0.0":
                        net_cam = ipaddress.IPv4Network(f"{ip}/{mask}", strict=False)
                        subnet_ok = ipaddress.IPv4Address(host_ip) in net_cam
                except Exception:
                    subnet_ok = True
                if g.nNetExport:
                    self._host_net_ip_int = int(g.nNetExport)
                meta = MvsCameraInfo(
                    index=i, layer="GigE", model=model, serial=serial, user_name=uname,
                    current_ip=ip, subnet_mask=mask, gateway=gw, host_net_ip=host_ip, subnet_ok=subnet_ok,
                )
            else:
                u = raw_info.SpecialInfo.stUsb3VInfo
                model = bytes(u.chModelName).split(b"\x00")[0].decode("utf-8", "ignore").strip()
                serial = bytes(u.chSerialNumber).split(b"\x00")[0].decode("utf-8", "ignore").strip()
                uname = bytes(u.chUserDefinedName).split(b"\x00")[0].decode("utf-8", "ignore").strip()
                meta = MvsCameraInfo(index=i, layer="USB3", model=model, serial=serial, user_name=uname)
            items.append((meta, raw_info))
        return items, dev_list

    def auto_align_subnets(self) -> int:
        """Use volatile MV_GIGE_ForceIpEx to align any off-subnet GigE cameras with the host NIC."""
        mvs = self._mvs
        mismatched = [(m, r) for (m, r) in self._discovered if m.layer == "GigE" and not m.subnet_ok and m.host_net_ip]
        if not mismatched:
            return 0

        self._log(f"[MVS] 检测到 {len(mismatched)} 台相机与主机网卡子网不匹配，正在自动执行同网段临时对齐 (ForceIp)...")
        aligned = 0
        used_ips = {m.host_net_ip for (m, _) in self._discovered if m.host_net_ip}
        for (m, _) in self._discovered:
            if m.subnet_ok and m.current_ip:
                used_ips.add(m.current_ip)

        for idx, (meta, raw_info) in enumerate(mismatched):
            host_parts = [int(x) for x in meta.host_net_ip.split(".")]
            is_apipa = (host_parts[0] == 169 and host_parts[1] == 254)
            mask_str = "255.255.0.0" if is_apipa else "255.255.255.0"
            cand_last = 201 + idx
            while f"{host_parts[0]}.{host_parts[1]}.{host_parts[2]}.{cand_last}" in used_ips and cand_last < 250:
                cand_last += 1
            new_ip = f"{host_parts[0]}.{host_parts[1]}.{host_parts[2]}.{cand_last}"
            used_ips.add(new_ip)

            cam = mvs.MvCamera()
            if cam.MV_CC_CreateHandle(raw_info) == 0:
                ret = cam.MV_GIGE_ForceIpEx(_ip_to_int(new_ip), _ip_to_int(mask_str), 0)
                cam.MV_CC_DestroyHandle()
                if ret == 0:
                    aligned += 1
                    self._log(f"  -> {meta.serial}: {meta.current_ip} => {new_ip} ({mask_str})")
                else:
                    self._log(f"  -> {meta.serial} ForceIp 失败 0x{ret:08x}")
        if aligned > 0:
            time.sleep(0.8)
            self._discovered, self._dev_list = self._enum_once()
        return aligned

    def discover(self) -> List[MvsCameraInfo]:
        if not self._ensure_sdk():
            return []
        self._discovered, self._dev_list = self._enum_once()
        if bool(self.sync_cfg.get("auto_align_camera_ip", True)):
            self.auto_align_subnets()
        infos = [m for (m, _) in self._discovered]
        self._log(f"[MVS] 扫描完成，共发现 {len(infos)} 台相机")
        return infos

    def connect_all(self) -> int:
        if not self._discovered:
            self.discover()
        known_slots: Dict[str, str] = self.cam_cfg.get("known_slots", {})
        next_extra = 1
        connected = 0
        total_n = max(1, len(self._discovered))

        for meta, raw_info in self._discovered:
            with self._workers_lock:
                already = meta.serial in self._workers
            if already:
                connected += 1
                continue
            slot = known_slots.get(meta.serial)
            if not slot:
                slot = f"Cam_{next_extra}"
                next_extra += 1
            worker = _MvsCameraWorker(
                self._mvs, raw_info, meta, slot, self.cam_cfg, self.sync_cfg, total_n, self._log
            )
            worker.set_trigger_id_provider(lambda: self._current_trigger_id)
            if worker.open_and_configure():
                if worker.start_grabbing():
                    with self._workers_lock:
                        self._workers[meta.serial] = worker
                    connected += 1
                else:
                    worker.close()

        # Log bandwidth summary once connected
        if connected > 0:
            eff_fps = (
                10.0 / max(1, int(self.sync_cfg.get("lidar_scan_divider", 5)))
                if str(self.sync_cfg.get("mode", "lidar_action")).lower() == "lidar_action"
                else float(self.cam_cfg.get("target_fps", 2.0))
            )
            b = compute_bandwidth_budget(
                num_cameras=connected,
                fps=eff_fps,
                nic_link_mbps=float(self.cam_cfg.get("nic_link_mbps", 1000)),
            )
            self._log(
                f"[带宽预算] {connected}路相机 @ {eff_fps:.2f}Hz + HDL-32E = {b['wire_total_mbps']} / {b['nic_link_mbps']} Mbps "
                f"({b['utilization_pct']}%, 状态={b['level']}, 建议 GevSCPD={b['recommended_scpd']})"
            )
        return connected

    def update_config(self, cam_cfg: Dict[str, Any], sync_cfg: Optional[Dict[str, Any]] = None) -> None:
        self.cam_cfg = cam_cfg
        if sync_cfg is not None:
            self.sync_cfg = sync_cfg
        with self._workers_lock:
            workers = list(self._workers.values())
        for w in workers:
            w.total_cam_count = max(1, len(workers))
            w.apply_parameters(cam_cfg, self.sync_cfg)

    def issue_action_command(self, trigger_id: int = -1) -> int:
        """Broadcast one GigE Vision Action1 hardware trigger packet to all cameras simultaneously."""
        with self._workers_lock:
            has_workers = bool(self._workers)
        if self._mvs is None or not has_workers:
            return -1
        mvs = self._mvs
        with self._action_lock:
            self._current_trigger_id = trigger_id
            act_info = mvs.MV_ACTION_CMD_INFO()
            memset(byref(act_info), 0, sizeof(act_info))
            act_info.nDeviceKey = int(self.sync_cfg.get("action_device_key", 1))
            act_info.nGroupKey = int(self.sync_cfg.get("action_group_key", 1))
            act_info.nGroupMask = int(self.sync_cfg.get("action_group_mask", 1))
            act_info.bActionTimeEnable = 0
            act_info.pBroadcastAddress = b"255.255.255.255"
            act_info.nTimeOut = 0
            if self._host_net_ip_int:
                act_info.bSpecialNetEnable = 1
                act_info.nSpecialNetIP = self._host_net_ip_int
            act_res = mvs.MV_ACTION_CMD_RESULT_LIST()
            return int(mvs.MvCamera.MV_GIGE_IssueActionCommand(act_info, act_res))

    def start_recording_all(self, session_dir: Path, start_gate: Optional[threading.Event] = None) -> Dict[str, Path]:
        self._current_trigger_id = -1
        paths: Dict[str, Path] = {}
        with self._workers_lock:
            items = list(self._workers.items())
        for sn, w in items:
            paths[sn] = w.start_recording(session_dir, start_gate=start_gate)
        return paths

    def stop_recording_all(self) -> Dict[str, Optional[Path]]:
        out: Dict[str, Optional[Path]] = {}
        with self._workers_lock:
            items = list(self._workers.items())
        for sn, w in items:
            out[sn] = w.stop_recording()
        return out

    def capture_snapshots_all(self, snapshot_dir: Path, filename_stem: Optional[str] = None) -> Dict[str, Tuple[bool, str, float]]:
        results: Dict[str, Tuple[bool, str, float]] = {}
        threads: List[threading.Thread] = []
        lock = threading.Lock()
        stem = filename_stem or datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

        def _snap(sn: str, worker: _MvsCameraWorker) -> None:
            out_p = snapshot_dir / f"{worker.slot}_{sn}" / f"{stem}.jpg"
            res = worker.capture_snapshot(out_p)
            with lock:
                results[sn] = res

        with self._workers_lock:
            items = list(self._workers.items())
        for sn, w in items:
            t = threading.Thread(target=_snap, args=(sn, w), daemon=True)
            t.start()
            threads.append(t)

        if str(self.sync_cfg.get("mode", "lidar_action")).lower() == "lidar_action":
            time.sleep(0.05)
            self.issue_action_command(trigger_id=999999)

        for t in threads:
            t.join(timeout=4.0)
        return results

    def get_all_stats(self) -> List[CameraStats]:
        with self._workers_lock:
            workers = list(self._workers.values())
        return sorted([w.get_stats() for w in workers], key=lambda s: s.slot)

    def get_preview_frames(self) -> Dict[str, Optional[np.ndarray]]:
        with self._workers_lock:
            items = list(self._workers.items())
        return {sn: w.get_preview_bgr() for sn, w in items}

    def close_all(self) -> None:
        with self._workers_lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for w in workers:
            w.close()
        if self._sdk_initialized and self._mvs is not None:
            try:
                self._mvs.MvCamera.MV_CC_Finalize()
            except Exception:
                pass
            self._sdk_initialized = False


class SimulatedCameraManager:
    """Offline 6-camera simulator matching the exact MV-CB060-10GC-S serials, PTP, and Action1 API."""

    def __init__(
        self,
        cam_cfg: Dict[str, Any],
        sync_cfg: Optional[Dict[str, Any]] = None,
        log_cb: Optional[Callable[[str], None]] = None,
        sim_size: Tuple[int, int] = (960, 640),
    ) -> None:
        self.cam_cfg = cam_cfg
        self.sync_cfg = sync_cfg or {}
        self._log = log_cb or (lambda msg: None)
        self.sim_w, self.sim_h = sim_size
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._rec_lock = threading.Lock()
        self._rec_active = False
        self._rec_gate: Optional[threading.Event] = None
        self._writers: Dict[str, cv2.VideoWriter] = {}
        self._csv_fps: Dict[str, Any] = {}
        self._csv_writers: Dict[str, Any] = {}
        self._video_paths: Dict[str, Path] = {}
        self._preview_lock = threading.Lock()
        self._previews: Dict[str, np.ndarray] = {}
        self._stats_lock = threading.Lock()
        self._stats: Dict[str, CameraStats] = {}
        self._trig_evt = threading.Event()
        self._trig_id = -1

        known: Dict[str, str] = cam_cfg.get(
            "known_slots",
            {
                "DA4781827": "Cam1",
                "DA4781843": "Cam2",
                "DA7130249": "Cam3",
                "DA7130251": "Cam4",
                "DA9168307": "Cam5",
                "DA9168310": "Cam6",
            },
        )
        self._slots = list(known.items())

    def discover(self) -> List[MvsCameraInfo]:
        infos = [
            MvsCameraInfo(
                index=idx, layer="SIM-GigE", model="MV-CB060-10GC-S", serial=sn, user_name="",
                current_ip=f"192.168.1.{211 + idx}", subnet_mask="255.255.255.0", host_net_ip="192.168.1.100",
            )
            for idx, (sn, _) in enumerate(self._slots)
        ]
        self._log(f"[模拟相机] 已生成 {len(infos)} 路模拟 MV-CB060-10GC-S 相机")
        return infos

    def connect_all(self) -> int:
        if self._thread and self._thread.is_alive():
            return len(self._slots)
        with self._stats_lock:
            for idx, (sn, slot) in enumerate(self._slots):
                self._stats[sn] = CameraStats(
                    slot=slot, model="MV-CB060-10GC-S", serial=sn, ip=f"192.168.1.{211 + idx} (SIM)",
                    connected=True, grabbing=True, width=self.sim_w, height=self.sim_h,
                    ptp_status="Master" if idx == 0 else "Slave",
                )
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._sim_loop, name="SimCamLoop", daemon=True)
        self._thread.start()
        return len(self._slots)

    def update_config(self, cam_cfg: Dict[str, Any], sync_cfg: Optional[Dict[str, Any]] = None) -> None:
        self.cam_cfg = cam_cfg
        if sync_cfg is not None:
            self.sync_cfg = sync_cfg

    def issue_action_command(self, trigger_id: int = -1) -> int:
        self._trig_id = trigger_id
        self._trig_evt.set()
        return 0

    def start_recording_all(self, session_dir: Path, start_gate: Optional[threading.Event] = None) -> Dict[str, Path]:
        mode = str(self.sync_cfg.get("mode", "lidar_action")).lower()
        fps = 10.0 / max(1, int(self.sync_cfg.get("lidar_scan_divider", 5))) if mode == "lidar_action" else max(1.0, float(self.cam_cfg.get("target_fps", 2.0)))
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        out_dirs: Dict[str, Path] = {}
        with self._rec_lock:
            self._writers.clear()
            self._csv_fps.clear()
            self._csv_writers.clear()
            self._video_paths.clear()
            dt_str = datetime.now().strftime("%Y%m%d%H%M%S%f")[:-3]
            for sn, _ in self._slots:
                cdir = session_dir / f"MV-CB060-10GC-S({sn})"
                cdir.mkdir(parents=True, exist_ok=True)
                vpath = cdir / f"Video_{dt_str}.avi"
                self._writers[sn] = cv2.VideoWriter(str(vpath), fourcc, fps, (self.sim_w, self.sim_h))
                fp = (cdir / "frame_timestamps.csv").open("w", newline="", encoding="utf-8")
                cw = csv.writer(fp)
                cw.writerow(["frame_idx", "trigger_id", "host_ts", "mono_ts", "dev_frame_num", "dev_timestamp_ticks", "ptp_status", "width", "height", "lost_packets"])
                self._csv_fps[sn] = fp
                self._csv_writers[sn] = cw
                self._video_paths[sn] = vpath
                out_dirs[sn] = cdir
                with self._stats_lock:
                    self._stats[sn].recording = True
                    self._stats[sn].recorded_frames = 0
                    self._stats[sn].video_path = str(vpath)
            self._rec_gate = start_gate
            self._rec_active = True
        return out_dirs

    def stop_recording_all(self) -> Dict[str, Optional[Path]]:
        with self._rec_lock:
            self._rec_active = False
            self._rec_gate = None
            for w in self._writers.values():
                w.release()
            for fp in self._csv_fps.values():
                fp.flush()
                fp.close()
            self._writers.clear()
            self._csv_fps.clear()
            self._csv_writers.clear()
            paths = dict(self._video_paths)
        with self._stats_lock:
            for st in self._stats.values():
                st.recording = False
        return paths

    def capture_snapshots_all(self, snapshot_dir: Path, filename_stem: Optional[str] = None) -> Dict[str, Tuple[bool, str, float]]:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        res: Dict[str, Tuple[bool, str, float]] = {}
        now = time.time()
        stem = filename_stem or datetime.fromtimestamp(now).strftime("%Y%m%d_%H%M%S_%f")[:-3]
        with self._preview_lock:
            for sn, slot in self._slots:
                img = self._previews.get(sn)
                if img is None:
                    img = self._make_frame(slot, sn, 0, now)
                out_p = snapshot_dir / f"{slot}_{sn}" / f"{stem}.jpg"
                res[sn] = (_save_jpg_unicode(out_p, img, quality=95), str(out_p), now)
        return res

    def get_all_stats(self) -> List[CameraStats]:
        with self._stats_lock:
            return sorted([CameraStats(**s.__dict__) for s in self._stats.values()], key=lambda x: x.slot)

    def get_preview_frames(self) -> Dict[str, Optional[np.ndarray]]:
        with self._preview_lock:
            return {k: v.copy() for k, v in self._previews.items()}

    def close_all(self) -> None:
        self.stop_recording_all()
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _make_frame(self, slot: str, sn: str, idx: int, ts: float) -> np.ndarray:
        hue_seed = (sum(ord(c) for c in sn) * 19) % 180
        img = np.zeros((self.sim_h, self.sim_w, 3), dtype=np.uint8)
        img[:, :] = (28, 34, 42)
        cx = int((idx * 27) % self.sim_w)
        cv2.rectangle(img, (cx, 120), (min(self.sim_w - 1, cx + 80), 340), (60 + hue_seed % 140, 180, 90), -1)
        cv2.putText(img, f"{slot} | MV-CB060-10GC-S ({sn})", (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2)
        cv2.putText(img, f"Frame #{idx} | {datetime.fromtimestamp(ts).strftime('%H:%M:%S.%f')[:-3]}", (24, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (120, 230, 255), 2)
        return img

    def _sim_loop(self) -> None:
        frame_idx = 0
        while not self._stop_evt.is_set():
            mode = str(self.sync_cfg.get("mode", "lidar_action")).lower()
            if mode == "lidar_action":
                if not self._trig_evt.wait(timeout=0.25):
                    continue
                self._trig_evt.clear()
                trig_id = self._trig_id
            else:
                trig_id = -1

            t0 = time.perf_counter()
            host_ts = time.time()
            dev_ns = int(host_ts * 1e9)
            fps = 10.0 / max(1, int(self.sync_cfg.get("lidar_scan_divider", 5))) if mode == "lidar_action" else max(1.0, float(self.cam_cfg.get("target_fps", 2.0)))

            for idx, (sn, slot) in enumerate(self._slots):
                img = self._make_frame(slot, sn, frame_idx, host_ts)
                with self._preview_lock:
                    self._previews[sn] = img
                with self._rec_lock:
                    if self._rec_active and (self._rec_gate is None or self._rec_gate.is_set()):
                        if sn in self._writers:
                            self._writers[sn].write(img)
                            rec_n = self._stats[sn].recorded_frames
                            self._csv_writers[sn].writerow(
                                [rec_n, trig_id, f"{host_ts:.6f}", f"{t0:.6f}", frame_idx, dev_ns + idx * 5000, "Master" if idx == 0 else "Slave", self.sim_w, self.sim_h, 0]
                            )
                            with self._stats_lock:
                                self._stats[sn].recorded_frames += 1
                with self._stats_lock:
                    self._stats[sn].total_frames += 1
                    self._stats[sn].fps = fps
                    self._stats[sn].last_dev_ts = dev_ns + idx * 5000
            frame_idx += 1
            if mode != "lidar_action":
                time.sleep(max(0.01, (1.0 / fps) - (time.perf_counter() - t0)))
