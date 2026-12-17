# -*- coding: utf-8 -*-
"""Velodyne HDL-32E UDP receiver, libpcap v2.4 writer, and live BEV preview."""

from __future__ import annotations

import csv
import math
import socket
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np

# Standard Velodyne HDL-32E vertical elevation angles (degrees) by laser ID 0..31
HDL32E_ELEVATIONS_DEG = np.array(
    [
        -30.67, -9.33, -29.33, -8.00, -28.00, -6.66, -26.67, -5.33,
        -25.33, -4.00, -24.00, -2.67, -22.67, -1.33, -21.33, 0.00,
        -20.00, 1.33, -18.67, 2.67, -17.33, 4.00, -16.00, 5.33,
        -14.67, 6.67, -13.33, 8.00, -12.00, 9.33, -10.67, 10.67,
    ],
    dtype=np.float32,
)
HDL32E_COS_ELEV = np.cos(np.deg2rad(HDL32E_ELEVATIONS_DEG))
HDL32E_SIN_ELEV = np.sin(np.deg2rad(HDL32E_ELEVATIONS_DEG))


def _ipv4_checksum(header: bytes) -> int:
    if len(header) % 2 == 1:
        header += b"\x00"
    words = struct.unpack(f"!{len(header)//2}H", header)
    total = sum(words)
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return (~total) & 0xFFFF


def build_ethernet_udp_frame(
    payload: bytes,
    src_ip: str = "192.168.0.200",
    src_port: int = 2368,
    dst_ip: str = "255.255.255.255",
    dst_port: int = 2368,
    ip_id: int = 0,
) -> bytes:
    """Wrap a UDP payload in Ethernet + IPv4 + UDP headers for standard PCAP."""
    dst_mac = b"\xff\xff\xff\xff\xff\xff"
    src_mac = b"\x60\x76\x88\x00\x00\x01"  # Velodyne OUI
    eth_header = dst_mac + src_mac + b"\x08\x00"

    udp_len = 8 + len(payload)
    ip_total_len = 20 + udp_len
    src_ip_b = socket.inet_aton(src_ip)
    dst_ip_b = socket.inet_aton(dst_ip)

    ip_hdr_no_csum = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,          # Version 4, IHL 5
        0x00,          # DSCP/ECN
        ip_total_len,
        ip_id & 0xFFFF,
        0x4000,        # Don't Fragment
        64,            # TTL
        17,            # Protocol UDP
        0,             # Checksum placeholder
        src_ip_b,
        dst_ip_b,
    )
    csum = _ipv4_checksum(ip_hdr_no_csum)
    ip_header = ip_hdr_no_csum[:10] + struct.pack("!H", csum) + ip_hdr_no_csum[12:]
    udp_header = struct.pack("!HHHH", src_port, dst_port, udp_len, 0)
    return eth_header + ip_header + udp_header + payload


class PcapWriter:
    """Buffered libpcap v2.4 writer (LINKTYPE_ETHERNET = 1, microsecond precision)."""

    GLOBAL_HEADER = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)

    def __init__(self, path: Path | str, buffer_bytes: int = 1024 * 1024) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("wb", buffering=buffer_bytes)
        self._fp.write(self.GLOBAL_HEADER)
        self._lock = threading.Lock()
        self._ip_id = 0
        self.packet_count = 0
        self.bytes_written = len(self.GLOBAL_HEADER)

    def write_udp_packet(
        self,
        ts_sec: float,
        payload: bytes,
        src_ip: str,
        src_port: int,
        dst_port: int,
        dst_ip: str = "255.255.255.255",
    ) -> None:
        sec = int(ts_sec)
        usec = int((ts_sec - sec) * 1_000_000)
        if usec >= 1_000_000:
            sec += 1
            usec -= 1_000_000
        with self._lock:
            self._ip_id = (self._ip_id + 1) & 0xFFFF
            frame = build_ethernet_udp_frame(
                payload=payload,
                src_ip=src_ip,
                src_port=src_port,
                dst_ip=dst_ip,
                dst_port=dst_port,
                ip_id=self._ip_id,
            )
            pkt_len = len(frame)
            rec_hdr = struct.pack("<IIII", sec, usec, pkt_len, pkt_len)
            self._fp.write(rec_hdr)
            self._fp.write(frame)
            self.packet_count += 1
            self.bytes_written += 16 + pkt_len

    def flush(self) -> None:
        with self._lock:
            if not self._fp.closed:
                self._fp.flush()

    def close(self) -> None:
        with self._lock:
            if not self._fp.closed:
                self._fp.flush()
                self._fp.close()


def quick_decode_hdl32e_packet(payload: bytes) -> Tuple[np.ndarray, float, int]:
    """Decode a 1206-byte HDL-32E packet into (N, 4) [x, y, z, intensity], last_azimuth_deg, sensor_ts_us."""
    if len(payload) < 1206:
        return np.empty((0, 4), dtype=np.float32), 0.0, 0

    sensor_ts_us = struct.unpack_from("<I", payload, 1200)[0]
    raw = np.frombuffer(payload[:1200], dtype=np.uint8).reshape(12, 100)
    # Check firing block flags 0xFFEE -> little endian bytes [0xFF, 0xEE]
    valid_blocks = (raw[:, 0] == 0xFF) & (raw[:, 1] == 0xEE)
    if not np.any(valid_blocks):
        return np.empty((0, 4), dtype=np.float32), 0.0, sensor_ts_us

    blocks = raw[valid_blocks]
    az_u16 = blocks[:, 2].astype(np.uint16) | (blocks[:, 3].astype(np.uint16) << 8)
    az_deg = az_u16.astype(np.float32) * 0.01
    az_rad = np.deg2rad(az_deg)[:, None]  # (B, 1)

    ch = blocks[:, 4:].reshape(-1, 32, 3)
    dist_u16 = ch[:, :, 0].astype(np.uint16) | (ch[:, :, 1].astype(np.uint16) << 8)
    dist_m = dist_u16.astype(np.float32) * 0.002  # 2 mm resolution
    intensity = ch[:, :, 2].astype(np.float32)

    xy = dist_m * HDL32E_COS_ELEV[None, :]
    x = xy * np.sin(az_rad)
    y = xy * np.cos(az_rad)
    z = dist_m * HDL32E_SIN_ELEV[None, :]

    mask = (dist_m > 0.2) & (dist_m < 100.0)
    pts = np.stack([x[mask], y[mask], z[mask], intensity[mask]], axis=-1)
    return pts, float(az_deg[-1]), int(sensor_ts_us)


def quick_decode_hdl32e_packet_with_rings(payload: bytes) -> Tuple[np.ndarray, float, int, int]:
    """Decode HDL-32E packet and also return a 32-bit bitmask of laser channels with valid returns."""
    if len(payload) < 1206:
        return np.empty((0, 4), dtype=np.float32), 0.0, 0, 0

    sensor_ts_us = struct.unpack_from("<I", payload, 1200)[0]
    raw = np.frombuffer(payload[:1200], dtype=np.uint8).reshape(12, 100)
    valid_blocks = (raw[:, 0] == 0xFF) & (raw[:, 1] == 0xEE)
    if not np.any(valid_blocks):
        return np.empty((0, 4), dtype=np.float32), 0.0, sensor_ts_us, 0

    blocks = raw[valid_blocks]
    az_u16 = blocks[:, 2].astype(np.uint16) | (blocks[:, 3].astype(np.uint16) << 8)
    az_deg = az_u16.astype(np.float32) * 0.01
    az_rad = np.deg2rad(az_deg)[:, None]

    ch = blocks[:, 4:].reshape(-1, 32, 3)
    dist_u16 = ch[:, :, 0].astype(np.uint16) | (ch[:, :, 1].astype(np.uint16) << 8)
    dist_m = dist_u16.astype(np.float32) * 0.002
    intensity = ch[:, :, 2].astype(np.float32)

    xy = dist_m * HDL32E_COS_ELEV[None, :]
    x = xy * np.sin(az_rad)
    y = xy * np.cos(az_rad)
    z = dist_m * HDL32E_SIN_ELEV[None, :]

    mask = (dist_m > 0.2) & (dist_m < 100.0)
    ring_active = np.any(mask, axis=0)
    ring_mask = 0
    for ch_id in np.flatnonzero(ring_active):
        ring_mask |= 1 << int(ch_id)
    pts = np.stack([x[mask], y[mask], z[mask], intensity[mask]], axis=-1)
    return pts, float(az_deg[-1]), int(sensor_ts_us), ring_mask


@dataclass
class LidarStats:
    online: bool = False
    recording: bool = False
    source_ip: str = ""
    total_packets: int = 0
    recorded_packets: int = 0
    recorded_bytes: int = 0
    pps: float = 0.0
    scan_hz: float = 0.0
    recorded_scans: int = 0
    active_rings: int = 0
    scan_points_est: int = 0
    last_packet_host_ts: float = 0.0
    last_error: str = ""


class VelodyneLidarManager:
    """Manages live UDP listening, BEV preview buffering, and synchronized PCAP recording."""

    def __init__(
        self,
        bind_ip: str = "0.0.0.0",
        data_port: int = 2368,
        position_port: int = 8308,
        record_position_port: bool = True,
        recv_buf_mb: int = 16,
        log_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.bind_ip = bind_ip
        self.data_port = data_port
        self.position_port = position_port
        self.record_position_port = record_position_port
        self.recv_buf_mb = recv_buf_mb
        self._log_cb = log_cb or (lambda msg: None)

        self._stop_evt = threading.Event()
        self._data_thread: Optional[threading.Thread] = None
        self._pos_thread: Optional[threading.Thread] = None
        self._rec_lock = threading.Lock()
        self._writer: Optional[PcapWriter] = None
        self._scan_csv_fp = None
        self._scan_csv_writer = None
        self._record_start_gate: Optional[threading.Event] = None
        self._pcap_path: Optional[Path] = None
        self._rec_scan_idx: int = 0
        self._rec_scan_pkts: int = 0

        self._stats = LidarStats()
        self._stats_lock = threading.Lock()

        # Preview scan accumulation (single 360-deg revolution)
        self._preview_lock = threading.Lock()
        self._latest_scan_pts = np.empty((0, 4), dtype=np.float32)
        self._accum_pts: list[np.ndarray] = []
        self._accum_ring_mask: int = 0
        self._last_az: float = -1.0
        self._total_scans: int = 0
        self._scan_cb_lock = threading.Lock()
        self._scan_cb: Optional[Callable[[int, float, int, bool], None]] = None

    def set_scan_callback(self, cb: Optional[Callable[[int, float, int, bool], None]]) -> None:
        """Register callback(scan_idx, host_ts, sensor_ts_us, is_recording) fired on each 0-deg scan wrap."""
        with self._scan_cb_lock:
            self._scan_cb = cb

    def start_listening(self) -> bool:
        if self._data_thread and self._data_thread.is_alive():
            return True
        self._stop_evt.clear()
        self._data_thread = threading.Thread(target=self._data_loop, name="LidarDataUDP", daemon=True)
        self._data_thread.start()
        if self.record_position_port and self.position_port > 0:
            self._pos_thread = threading.Thread(target=self._pos_loop, name="LidarPosUDP", daemon=True)
            self._pos_thread.start()
        self._log_cb(f"[LiDAR] 开始监听 UDP {self.bind_ip}:{self.data_port} (位置口 {self.position_port})")
        return True

    def stop_listening(self) -> None:
        self.stop_recording()
        self._stop_evt.set()
        if self._data_thread and self._data_thread.is_alive():
            self._data_thread.join(timeout=2.0)
        if self._pos_thread and self._pos_thread.is_alive():
            self._pos_thread.join(timeout=1.5)
        with self._stats_lock:
            self._stats.online = False
        self._log_cb("[LiDAR] 已停止监听")

    def start_recording(
        self,
        pcap_path: Path | str,
        scan_csv_path: Optional[Path | str] = None,
        start_gate: Optional[threading.Event] = None,
    ) -> Path:
        pcap_p = Path(pcap_path)
        writer = PcapWriter(pcap_p)
        csv_fp = None
        csv_writer = None
        if scan_csv_path:
            csv_p = Path(scan_csv_path)
            csv_p.parent.mkdir(parents=True, exist_ok=True)
            csv_fp = csv_p.open("w", newline="", encoding="utf-8")
            csv_writer = csv.writer(csv_fp)
            csv_writer.writerow(["scan_idx", "host_ts", "sensor_ts_us", "packet_count_in_scan", "total_packets"])

        with self._rec_lock:
            self._pcap_path = pcap_p
            self._writer = writer
            self._scan_csv_fp = csv_fp
            self._scan_csv_writer = csv_writer
            self._record_start_gate = start_gate
            # Reset per-session scan counter cleanly on every new recording!
            self._rec_scan_idx = 0
            self._rec_scan_pkts = 0
        with self._stats_lock:
            self._stats.recording = True
            self._stats.recorded_packets = 0
            self._stats.recorded_bytes = 0
            self._stats.recorded_scans = 0
        self._log_cb(f"[LiDAR] 准备录制 PCAP -> {pcap_p}")
        return pcap_p

    def stop_recording(self) -> Optional[Path]:
        with self._rec_lock:
            writer = self._writer
            csv_fp = self._scan_csv_fp
            pcap_p = self._pcap_path
            self._writer = None
            self._scan_csv_fp = None
            self._scan_csv_writer = None
            self._record_start_gate = None
            self._pcap_path = None
        if writer is not None:
            writer.close()
        if csv_fp is not None:
            try:
                csv_fp.flush()
                csv_fp.close()
            except Exception:
                pass
        with self._stats_lock:
            self._stats.recording = False
        if pcap_p:
            self._log_cb(f"[LiDAR] 停止录制 PCAP: {pcap_p.name} ({self._stats.recorded_packets} 包)")
        return pcap_p

    def get_stats(self) -> LidarStats:
        with self._stats_lock:
            now = time.time()
            st = LidarStats(**self._stats.__dict__)
            if st.last_packet_host_ts <= 0 or (now - st.last_packet_host_ts) > 2.0:
                st.online = False
                st.pps = 0.0
                st.scan_hz = 0.0
            return st

    def get_latest_preview_points(self) -> np.ndarray:
        with self._preview_lock:
            return self._latest_scan_pts.copy()

    def _open_udp_socket(self, port: int) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.recv_buf_mb * 1024 * 1024)
        except OSError:
            pass
        sock.bind((self.bind_ip, port))
        sock.settimeout(0.2)
        return sock

    def _data_loop(self) -> None:
        try:
            sock = self._open_udp_socket(self.data_port)
        except Exception as exc:
            with self._stats_lock:
                self._stats.last_error = f"绑定端口 {self.data_port} 失败: {exc}"
            self._log_cb(f"[LiDAR][错误] 绑定端口 {self.data_port} 失败: {exc}")
            return

        win_t0 = time.perf_counter()
        win_pkts = 0
        win_scans = 0
        preview_decim = 0
        latest_active_rings = 0
        latest_scan_pts_est = 0

        try:
            while not self._stop_evt.is_set():
                try:
                    payload, addr = sock.recvfrom(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break

                host_ts = time.time()
                src_ip, src_port = addr[0], addr[1]
                win_pkts += 1

                # Recording path (high priority, minimal overhead)
                is_rec_active = False
                rec_pkts = 0
                rec_bytes = 0
                cur_rec_scan_idx = 0
                with self._rec_lock:
                    writer = self._writer
                    gate = self._record_start_gate
                    if writer is not None and (gate is None or gate.is_set()):
                        writer.write_udp_packet(
                            ts_sec=host_ts,
                            payload=payload,
                            src_ip=src_ip,
                            src_port=src_port,
                            dst_port=self.data_port,
                        )
                        is_rec_active = True
                        self._rec_scan_pkts += 1
                        rec_pkts = writer.packet_count
                        rec_bytes = writer.bytes_written
                        cur_rec_scan_idx = self._rec_scan_idx

                # Azimuth wrap detection for scan counting, active ring health & preview
                scan_wrapped = False
                sensor_ts_us = 0
                if len(payload) >= 1206 and payload[0] == 0xFF and payload[1] == 0xEE:
                    az_first = (payload[2] | (payload[3] << 8)) * 0.01
                    sensor_ts_us = struct.unpack_from("<I", payload, 1200)[0]
                    if self._last_az >= 0 and az_first < self._last_az - 180.0:
                        scan_wrapped = True
                        win_scans += 1
                    self._last_az = az_first

                    # Downsample preview decoding (every 2nd packet keeps CPU < 2%)
                    preview_decim += 1
                    if preview_decim % 2 == 0:
                        pts, _, _, rmask = quick_decode_hdl32e_packet_with_rings(payload)
                        self._accum_ring_mask |= rmask
                        if pts.shape[0] > 0:
                            self._accum_pts.append(pts)
                    if scan_wrapped:
                        latest_active_rings = bin(self._accum_ring_mask).count("1")
                        self._accum_ring_mask = 0
                        if self._accum_pts:
                            scan_pts = np.concatenate(self._accum_pts, axis=0)
                            self._accum_pts.clear()
                            latest_scan_pts_est = int(scan_pts.shape[0] * 2)
                            with self._preview_lock:
                                self._latest_scan_pts = scan_pts
                        else:
                            latest_scan_pts_est = 0

                if scan_wrapped:
                    self._total_scans += 1
                    with self._scan_cb_lock:
                        cb = self._scan_cb
                    if cb is not None:
                        try:
                            cb(cur_rec_scan_idx if is_rec_active else self._total_scans, host_ts, sensor_ts_us, is_rec_active)
                        except Exception:
                            pass

                if scan_wrapped and is_rec_active:
                    with self._rec_lock:
                        if self._scan_csv_writer is not None:
                            self._scan_csv_writer.writerow(
                                [self._rec_scan_idx, f"{host_ts:.6f}", sensor_ts_us, self._rec_scan_pkts, rec_pkts]
                            )
                            self._rec_scan_idx += 1
                            self._rec_scan_pkts = 0
                            cur_rec_scan_idx = self._rec_scan_idx
                            if self._rec_scan_idx % 10 == 0 and self._scan_csv_fp is not None:
                                try:
                                    self._scan_csv_fp.flush()
                                except Exception:
                                    pass

                # Update stats periodically or on packet
                now_perf = time.perf_counter()
                dt = now_perf - win_t0
                with self._stats_lock:
                    self._stats.online = True
                    self._stats.source_ip = src_ip
                    self._stats.total_packets += 1
                    self._stats.last_packet_host_ts = host_ts
                    if scan_wrapped:
                        self._stats.active_rings = latest_active_rings
                        self._stats.scan_points_est = latest_scan_pts_est
                    if is_rec_active:
                        self._stats.recorded_packets = rec_pkts
                        self._stats.recorded_bytes = rec_bytes
                        self._stats.recorded_scans = cur_rec_scan_idx
                    if dt >= 0.5:
                        self._stats.pps = win_pkts / dt
                        self._stats.scan_hz = win_scans / dt
                        win_t0 = now_perf
                        win_pkts = 0
                        win_scans = 0
        finally:
            sock.close()

    def _pos_loop(self) -> None:
        try:
            sock = self._open_udp_socket(self.position_port)
        except Exception:
            return
        try:
            while not self._stop_evt.is_set():
                try:
                    payload, addr = sock.recvfrom(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break
                host_ts = time.time()
                with self._rec_lock:
                    writer = self._writer
                    gate = self._record_start_gate
                    if writer is not None and (gate is None or gate.is_set()):
                        writer.write_udp_packet(
                            ts_sec=host_ts,
                            payload=payload,
                            src_ip=addr[0],
                            src_port=addr[1],
                            dst_port=self.position_port,
                        )
        finally:
            sock.close()


class SimulatedLidarSender:
    """Generates valid 1206-byte Velodyne HDL-32E UDP packets for offline/mock testing."""

    def __init__(self, target_ip: str = "127.0.0.1", target_port: int = 2368, rpm: float = 600.0) -> None:
        self.target_ip = target_ip
        self.target_port = target_port
        self.rpm = rpm
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, name="SimLidarSender", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        t_start = time.perf_counter()
        az = 0.0
        # HDL-32E sends ~1808 packets/s at 10 Hz (~180 packets/rev, 12 blocks/pkt => 0.166 deg/block)
        # For lightweight simulation, send ~360 packets/s (~36 packets/rev => 0.833 deg/block)
        deg_per_block = 360.0 / (36 * 12)
        pkt_interval = 1.0 / (36.0 * (self.rpm / 60.0))
        try:
            while not self._stop_evt.is_set():
                buf = bytearray(1206)
                for b in range(12):
                    off = b * 100
                    buf[off] = 0xFF
                    buf[off + 1] = 0xEE
                    az_u16 = int(round((az % 360.0) * 100.0)) % 36000
                    struct.pack_into("<H", buf, off + 2, az_u16)
                    az_rad = math.radians(az)
                    # Synthetic rectangular substation room + cylindrical transformer
                    cos_a = max(abs(math.cos(az_rad)), 1e-3)
                    sin_a = max(abs(math.sin(az_rad)), 1e-3)
                    room_r = min(8.0 / cos_a, 6.0 / sin_a)
                    for ch in range(32):
                        c_off = off + 4 + ch * 3
                        d = room_r + 0.3 * math.sin(az_rad * 3.0 + ch * 0.2)
                        dist_raw = int(max(0.5, min(50.0, d)) / 0.002)
                        inten = int(80 + 120 * abs(math.sin(az_rad + ch * 0.1))) & 0xFF
                        struct.pack_into("<HB", buf, c_off, dist_raw, inten)
                    az = (az + deg_per_block) % 360.0

                ts_us = int((time.perf_counter() - t_start) * 1_000_000) & 0xFFFFFFFF
                struct.pack_into("<IBB", buf, 1200, ts_us, 0x37, 0x21)  # 0x37=strongest, 0x21=HDL-32E
                sock.sendto(bytes(buf), (self.target_ip, self.target_port))
                time.sleep(pkt_interval)
        finally:
            sock.close()
