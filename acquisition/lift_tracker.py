# -*- coding: utf-8 -*-
"""Vertical lift platform height (delta_h) tracker.

Supports:
  1. XINJE (信捷) XD/XC PLC via Modbus RTU over RS485/RS232 (COM7, 19200 8E1, D1000 Float32 CDAB in mm)
     using zero-dependency Windows Win32 serial API (ctypes).
  2. Manual / motion-profile fallback & phase event tagging.
  3. Optional TCP height stream.
"""

from __future__ import annotations

import csv
import ctypes
import re
import socket
import struct
import threading
import time
import winreg
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


def list_active_com_ports() -> List[str]:
    """List currently active Windows COM ports from registry (instant, zero dependency)."""
    ports: List[str] = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\SERIALCOMM") as key:
            i = 0
            while True:
                try:
                    name, val, _ = winreg.EnumValue(key, i)
                    if isinstance(val, str) and val.upper().startswith("COM"):
                        # Prioritize FTDI VCP (\Device\VCP*) first!
                        if "VCP" in name.upper():
                            ports.insert(0, val.upper())
                        else:
                            ports.append(val.upper())
                    i += 1
                except OSError:
                    break
    except OSError:
        pass
    return ports

# Win32 Serial constants
GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
OPEN_EXISTING = 3
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
PURGE_TXCLEAR = 0x0004
PURGE_RXCLEAR = 0x0008

PARITY_MAP = {
    "none": 0,
    "n": 0,
    "odd": 1,
    "o": 1,
    "even": 2,
    "e": 2,
    "mark": 3,
    "space": 4,
}


class _DCB(ctypes.Structure):
    _fields_ = [
        ("DCBlength", wintypes.DWORD),
        ("BaudRate", wintypes.DWORD),
        ("fBinary", wintypes.DWORD, 1),
        ("fParity", wintypes.DWORD, 1),
        ("fOutxCtsFlow", wintypes.DWORD, 1),
        ("fOutxDsrFlow", wintypes.DWORD, 1),
        ("fDtrControl", wintypes.DWORD, 2),
        ("fDsrSensitivity", wintypes.DWORD, 1),
        ("fTXContinueOnXoff", wintypes.DWORD, 1),
        ("fOutX", wintypes.DWORD, 1),
        ("fInX", wintypes.DWORD, 1),
        ("fErrorChar", wintypes.DWORD, 1),
        ("fNull", wintypes.DWORD, 1),
        ("fRtsControl", wintypes.DWORD, 2),
        ("fAbortOnError", wintypes.DWORD, 1),
        ("fDummy2", wintypes.DWORD, 17),
        ("wReserved", wintypes.WORD),
        ("XonLim", wintypes.WORD),
        ("XoffLim", wintypes.WORD),
        ("ByteSize", wintypes.BYTE),
        ("Parity", wintypes.BYTE),
        ("StopBits", wintypes.BYTE),
        ("XonChar", ctypes.c_char),
        ("XoffChar", ctypes.c_char),
        ("ErrorChar", ctypes.c_char),
        ("EofChar", ctypes.c_char),
        ("EvtChar", ctypes.c_char),
        ("wReserved1", wintypes.WORD),
    ]


class _COMMTIMEOUTS(ctypes.Structure):
    _fields_ = [
        ("ReadIntervalTimeout", wintypes.DWORD),
        ("ReadTotalTimeoutMultiplier", wintypes.DWORD),
        ("ReadTotalTimeoutConstant", wintypes.DWORD),
        ("WriteTotalTimeoutMultiplier", wintypes.DWORD),
        ("WriteTotalTimeoutConstant", wintypes.DWORD),
    ]


class Win32SerialPort:
    """Zero-dependency Windows serial port wrapper using kernel32.dll."""

    def __init__(
        self,
        port: str = "COM7",
        baudrate: int = 19200,
        parity: str = "Even",
        bytesize: int = 8,
        stopbits: int = 0,  # 0 = ONESTOPBIT, 2 = TWOSTOPBITS
        timeout_ms: int = 120,
    ) -> None:
        self.port = port
        self.baudrate = int(baudrate)
        self.parity = PARITY_MAP.get(str(parity).strip().lower(), 2)
        self.bytesize = int(bytesize)
        self.stopbits = int(stopbits)
        self.timeout_ms = int(timeout_ms)
        self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._k32.CreateFileW.restype = wintypes.HANDLE
        self._handle: Optional[int] = None

    @property
    def is_open(self) -> bool:
        return self._handle is not None and self._handle != INVALID_HANDLE_VALUE

    def open(self) -> None:
        if self.is_open:
            return
        dev_name = self.port if self.port.startswith("\\\\.\\") else f"\\\\.\\{self.port}"
        h = self._k32.CreateFileW(
            dev_name,
            GENERIC_READ | GENERIC_WRITE,
            0,
            None,
            OPEN_EXISTING,
            0,
            None,
        )
        if h == INVALID_HANDLE_VALUE or not h:
            err = ctypes.get_last_error()
            raise OSError(f"无法打开串口 {self.port} (WinError {err})")

        dcb = _DCB()
        dcb.DCBlength = ctypes.sizeof(_DCB)
        if not self._k32.GetCommState(h, ctypes.byref(dcb)):
            self._k32.CloseHandle(h)
            raise OSError(f"GetCommState 失败 (WinError {ctypes.get_last_error()})")

        dcb.BaudRate = self.baudrate
        dcb.fBinary = 1
        dcb.fParity = 1 if self.parity != 0 else 0
        dcb.fOutxCtsFlow = 0
        dcb.fOutxDsrFlow = 0
        dcb.fDtrControl = 1
        dcb.fRtsControl = 1
        dcb.fOutX = 0
        dcb.fInX = 0
        dcb.ByteSize = self.bytesize
        dcb.Parity = self.parity
        dcb.StopBits = self.stopbits

        if not self._k32.SetCommState(h, ctypes.byref(dcb)):
            self._k32.CloseHandle(h)
            raise OSError(f"SetCommState 失败 (WinError {ctypes.get_last_error()})")

        timeouts = _COMMTIMEOUTS(
            ReadIntervalTimeout=20,
            ReadTotalTimeoutMultiplier=2,
            ReadTotalTimeoutConstant=self.timeout_ms,
            WriteTotalTimeoutMultiplier=2,
            WriteTotalTimeoutConstant=self.timeout_ms,
        )
        self._k32.SetCommTimeouts(h, ctypes.byref(timeouts))
        self._k32.PurgeComm(h, PURGE_RXCLEAR | PURGE_TXCLEAR)
        self._handle = h

    def close(self) -> None:
        if self.is_open:
            try:
                self._k32.CloseHandle(self._handle)
            except Exception:
                pass
        self._handle = None

    def purge_rx(self) -> None:
        if self.is_open:
            self._k32.PurgeComm(self._handle, PURGE_RXCLEAR)

    def write(self, data: bytes) -> int:
        if not self.is_open:
            raise OSError("Serial port not open")
        written = wintypes.DWORD(0)
        ok = self._k32.WriteFile(self._handle, data, len(data), ctypes.byref(written), None)
        if not ok:
            raise OSError(f"WriteFile 失败 (WinError {ctypes.get_last_error()})")
        return int(written.value)

    def read(self, n_bytes: int) -> bytes:
        if not self.is_open:
            raise OSError("Serial port not open")
        buf = ctypes.create_string_buffer(n_bytes)
        read_n = wintypes.DWORD(0)
        ok = self._k32.ReadFile(self._handle, buf, n_bytes, ctypes.byref(read_n), None)
        if not ok:
            raise OSError(f"ReadFile 失败 (WinError {ctypes.get_last_error()})")
        return buf.raw[: int(read_n.value)]


def modbus_crc16(data: bytes) -> bytes:
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return struct.pack("<H", crc)


class XinjeModbusHeightClient:
    """Reads live height (mm) from XINJE XD/XC PLC Holding Register (default D1000 = 0x03E8 Float32 CDAB)."""

    def __init__(
        self,
        port: str = "COM7",
        baudrate: int = 19200,
        parity: str = "Even",
        slave_id: int = 1,
        register_addr: int = 1000,
        word_order: str = "CDAB",
    ) -> None:
        self.port_name = port
        self.baudrate = baudrate
        self.parity = parity
        self.slave_id = int(slave_id)
        self.register_addr = int(register_addr)
        self.word_order = word_order.upper()
        self._sp = Win32SerialPort(port=port, baudrate=baudrate, parity=parity, timeout_ms=120)
        self._req_pkt = self._build_read_req(self.slave_id, self.register_addr, 2)

    @staticmethod
    def _build_read_req(slave_id: int, reg_addr: int, count: int) -> bytes:
        body = struct.pack(">BBHH", slave_id & 0xFF, 0x03, reg_addr & 0xFFFF, count & 0xFFFF)
        return body + modbus_crc16(body)

    def connect(self) -> None:
        self._sp.open()

    def close(self) -> None:
        self._sp.close()

    def read_height_mm(self) -> Optional[float]:
        """Read 2 Holding Registers and decode IEEE-754 Float32 in mm."""
        if not self._sp.is_open:
            self._sp.open()
        self._sp.purge_rx()
        self._sp.write(self._req_pkt)
        # Expected reply: [slave, 0x03, 0x04, b0, b1, b2, b3, crcL, crcH] = 9 bytes
        resp = self._sp.read(9)
        if len(resp) != 9:
            return None
        if resp[0] != (self.slave_id & 0xFF) or resp[1] != 0x03 or resp[2] != 0x04:
            return None
        if modbus_crc16(resp[:-2]) != resp[-2:]:
            return None

        r0, r1 = struct.unpack(">HH", resp[3:7])
        if self.word_order == "ABCD":
            raw4 = struct.pack(">HH", r0, r1)
            val = struct.unpack(">f", raw4)[0]
        else:
            # XINJE default CDAB: low 16-bit word in D1000, high 16-bit word in D1001
            raw4 = struct.pack("<HH", r0, r1)
            val = struct.unpack("<f", raw4)[0]
        if not (-100000.0 < val < 100000.0):
            return None
        return float(val)


@dataclass
class LiftState:
    abs_height_mm: float = 0.0
    zero_offset_mm: float = 0.0
    height_m: float = 0.0
    phase: str = "idle"
    source: str = "manual"
    plc_online: bool = False
    port: str = ""
    last_update_ts: float = 0.0
    last_error: str = ""


class LiftHeightTracker:
    """Tracks live PLC height (mm) & delta_h (m) continuously and logs timestamped records during acquisition."""

    _NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")

    def __init__(self, lift_cfg: Dict[str, Any], log_cb: Optional[Callable[[str], None]] = None) -> None:
        self.cfg = lift_cfg
        self._log = log_cb or (lambda msg: None)
        self._lock = threading.Lock()
        zero_mm = float(lift_cfg.get("zero_offset_mm", 0.0))
        base_m = float(lift_cfg.get("base_height_m", 0.0))
        self._state = LiftState(
            abs_height_mm=base_m * 1000.0 + zero_mm,
            zero_offset_mm=zero_mm,
            height_m=base_m,
            phase="idle",
            source=str(lift_cfg.get("mode", "xinje_modbus")),
            plc_online=False,
            port=str(lift_cfg.get("serial_port", "COM7")),
            last_update_ts=time.time(),
        )
        self._phase_start_ts = time.time()
        self._phase_start_h = self._state.height_m
        self._speed = float(lift_cfg.get("default_speed_mps", 0.01))
        self._max_travel = float(lift_cfg.get("default_travel_m", 1.0))

        self._rec_fp = None
        self._rec_writer = None
        self._rec_t0 = 0.0

        self._stop_evt = threading.Event()
        self._poll_thread: Optional[threading.Thread] = None
        self._plc_client: Optional[XinjeModbusHeightClient] = None
        self._last_logged_online: Optional[bool] = None

    def start_monitoring(self) -> None:
        """Start continuous background height polling (PLC Modbus / TCP / manual)."""
        if self._poll_thread and self._poll_thread.is_alive():
            return
        self._stop_evt.clear()
        self._poll_thread = threading.Thread(target=self._monitor_loop, name="LiftHeightMonitor", daemon=True)
        self._poll_thread.start()

    def stop_monitoring(self) -> None:
        self.stop_recording()
        self._stop_evt.set()
        if self._poll_thread and self._poll_thread.is_alive():
            self._poll_thread.join(timeout=2.0)
        self._close_plc()

    def reconfigure(self, lift_cfg: Dict[str, Any]) -> None:
        was_running = bool(self._poll_thread and self._poll_thread.is_alive())
        self.cfg = lift_cfg
        self._stop_evt.set()
        if self._poll_thread and self._poll_thread.is_alive():
            self._poll_thread.join(timeout=2.0)
        self._close_plc()
        with self._lock:
            self._state.source = str(lift_cfg.get("mode", "xinje_modbus"))
            self._state.port = str(lift_cfg.get("serial_port", "COM7"))
            self._state.plc_online = False
        self._last_logged_online = None
        if was_running:
            self.start_monitoring()

    def _close_plc(self) -> None:
        if self._plc_client is not None:
            try:
                self._plc_client.close()
            except Exception:
                pass
            self._plc_client = None

    def get_state(self) -> LiftState:
        with self._lock:
            now = time.time()
            if not self._state.plc_online and self._state.source == "manual":
                h = self._state.height_m
                dt = max(0.0, now - self._phase_start_ts)
                if self._state.phase == "ascending":
                    h = min(self._max_travel, self._phase_start_h + self._speed * dt)
                elif self._state.phase == "descending":
                    h = max(0.0, self._phase_start_h - self._speed * dt)
                self._state.height_m = h
                self._state.abs_height_mm = h * 1000.0 + self._state.zero_offset_mm
                self._state.last_update_ts = now
            return LiftState(**self._state.__dict__)

    def tare_zero(self) -> float:
        """Set current PLC absolute height as Δh = 0.000 m reference."""
        st = self.get_state()
        now = time.time()
        with self._lock:
            self._state.zero_offset_mm = st.abs_height_mm
            self._state.height_m = 0.0
            self._phase_start_h = 0.0
            self._phase_start_ts = now
            self._write_row_locked(now, st.abs_height_mm, 0.0, self._state.phase, "tare_zero")
        self._log(f"[升降台] 已将当前位置 {st.abs_height_mm:.2f} mm 设为相对零点 (Δh = 0.000 m)")
        return st.abs_height_mm

    def reset_zero_offset(self) -> None:
        now = time.time()
        with self._lock:
            self._state.zero_offset_mm = 0.0
            self._state.height_m = self._state.abs_height_mm * float(self.cfg.get("unit_scale_to_m", 0.001))
            self._write_row_locked(now, self._state.abs_height_mm, self._state.height_m, self._state.phase, "reset_zero")
        self._log(f"[升降台] 已恢复 PLC 绝对零点: 当前 Δh = {self._state.height_m:.4f} m")

    def set_manual_height(self, height_m: float, note: str = "manual_set") -> None:
        now = time.time()
        with self._lock:
            self._state.height_m = float(height_m)
            self._state.abs_height_mm = float(height_m) * 1000.0 + self._state.zero_offset_mm
            self._state.last_update_ts = now
            self._phase_start_ts = now
            self._phase_start_h = float(height_m)
            self._write_row_locked(now, self._state.abs_height_mm, self._state.height_m, self._state.phase, note)
        self._log(f"[升降台] 手动设定高度 Δh = {height_m:.4f} m ({note})")

    def mark_phase(self, phase: str, height_override: Optional[float] = None) -> None:
        st = self.get_state()
        now = time.time()
        with self._lock:
            h = float(height_override) if height_override is not None else st.height_m
            abs_mm = st.abs_height_mm if height_override is None else (h * 1000.0 + self._state.zero_offset_mm)
            self._state.phase = phase
            self._state.height_m = h
            self._state.abs_height_mm = abs_mm
            self._state.last_update_ts = now
            self._phase_start_ts = now
            self._phase_start_h = h
            self._write_row_locked(now, abs_mm, h, phase, f"event:{phase}")
        self._log(f"[升降台] 状态标记 -> {phase} | 绝对={abs_mm:.2f} mm | Δh={h:.4f} m")

    def start_recording(self, csv_path: Path | str, session_t0: float) -> None:
        self.start_monitoring()
        p = Path(csv_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fp = p.open("w", newline="", encoding="utf-8")
        writer = csv.writer(fp)
        writer.writerow(["host_ts", "elapsed_s", "abs_height_mm", "delta_h_m", "phase", "source", "note"])
        st = self.get_state()
        with self._lock:
            self._rec_fp = fp
            self._rec_writer = writer
            self._rec_t0 = session_t0
            self._write_row_locked(time.time(), st.abs_height_mm, st.height_m, st.phase, "session_start")

    def stop_recording(self) -> None:
        st = self.get_state()
        with self._lock:
            if self._rec_writer is not None:
                self._write_row_locked(time.time(), st.abs_height_mm, st.height_m, st.phase, "session_end")
            if self._rec_fp is not None:
                try:
                    self._rec_fp.flush()
                    self._rec_fp.close()
                except Exception:
                    pass
            self._rec_fp = None
            self._rec_writer = None

    def _write_row_locked(self, ts: float, abs_mm: float, dh_m: float, phase: str, note: str) -> None:
        if self._rec_writer is not None:
            elapsed = ts - self._rec_t0 if self._rec_t0 > 0 else 0.0
            src = f"xinje_plc:{self._state.port}" if self._state.plc_online else self._state.source
            self._rec_writer.writerow(
                [f"{ts:.6f}", f"{elapsed:.4f}", f"{abs_mm:.3f}", f"{dh_m:.6f}", phase, src, note]
            )
            self._rec_row_cnt = getattr(self, "_rec_row_cnt", 0) + 1
            if self._rec_row_cnt % 20 == 0 and self._rec_fp is not None:
                try:
                    self._rec_fp.flush()
                except Exception:
                    pass

    def _monitor_loop(self) -> None:
        mode = str(self.cfg.get("mode", "xinje_modbus")).lower()
        if mode == "xinje_modbus":
            self._xinje_modbus_loop()
        elif mode == "tcp":
            self._tcp_poll_loop()
        else:
            while not self._stop_evt.is_set():
                st = self.get_state()
                with self._lock:
                    self._write_row_locked(time.time(), st.abs_height_mm, st.height_m, st.phase, "manual_tick")
                time.sleep(0.05)

    def _xinje_modbus_loop(self) -> None:
        port = str(self.cfg.get("serial_port", "COM7"))
        baud = int(self.cfg.get("serial_baudrate", 19200))
        parity = str(self.cfg.get("serial_parity", "Even"))
        slave = int(self.cfg.get("slave_id", 1))
        reg = int(self.cfg.get("height_register", 1000))
        word_order = str(self.cfg.get("word_order", "CDAB"))
        scale_m = float(self.cfg.get("unit_scale_to_m", 0.001))
        poll_interval = 1.0 / max(1.0, float(self.cfg.get("poll_hz", 20.0)))

        prev_mm: Optional[float] = None
        fail_count = 0

        while not self._stop_evt.is_set():
            t0 = time.perf_counter()
            if self._plc_client is None:
                # Try configured port first; if unavailable or "AUTO", auto-detect active FTDI VCP COM port
                candidates: List[str] = []
                if port and port.upper() != "AUTO":
                    candidates.append(port)
                for p in list_active_com_ports():
                    if p not in candidates:
                        candidates.append(p)
                if not candidates:
                    candidates = [port or "COM7"]

                connected_port = None
                last_exc: Optional[Exception] = None
                for cand in candidates:
                    try:
                        client = XinjeModbusHeightClient(
                            port=cand,
                            baudrate=baud,
                            parity=parity,
                            slave_id=slave,
                            register_addr=reg,
                            word_order=word_order,
                        )
                        client.connect()
                        # Quick verification read when auto-probing fallback ports
                        if cand == port or client.read_height_mm() is not None:
                            self._plc_client = client
                            connected_port = cand
                            with self._lock:
                                self._state.port = cand
                            fail_count = 0
                            break
                        client.close()
                    except Exception as exc:
                        last_exc = exc

                if self._plc_client is None:
                    with self._lock:
                        self._state.plc_online = False
                        self._state.last_error = str(last_exc or f"未检测到可用串口 ({port})")
                    if self._last_logged_online is not False:
                        self._log(f"[升降台 PLC] 连接 {port} ({baud} {parity}) 失败: {last_exc}，等待重试...")
                        self._last_logged_online = False
                    time.sleep(1.5)
                    continue

            try:
                val_mm = self._plc_client.read_height_mm()
                now = time.time()
                if val_mm is not None:
                    fail_count = 0
                    with self._lock:
                        dh_m = (val_mm - self._state.zero_offset_mm) * scale_m
                        # Auto-detect moving direction from live height delta
                        if prev_mm is not None:
                            diff = val_mm - prev_mm
                            if diff > 0.08:
                                self._state.phase = "ascending"
                            elif diff < -0.08:
                                self._state.phase = "descending"
                            elif abs(diff) <= 0.02 and self._state.phase in ("ascending", "descending"):
                                self._state.phase = "stopped"
                        prev_mm = val_mm
                        self._state.abs_height_mm = val_mm
                        self._state.height_m = dh_m
                        self._state.plc_online = True
                        self._state.last_update_ts = now
                        self._state.last_error = ""
                        self._write_row_locked(now, val_mm, dh_m, self._state.phase, "plc")
                    if self._last_logged_online is not True:
                        active_port = self._state.port or port
                        self._log(
                            f"[升降台 PLC] 已在线 ({active_port} {baud} 8E1 D{reg}) | 当前高度 = {val_mm:.2f} mm (Δh = {dh_m:.4f} m)"
                        )
                        self._last_logged_online = True
                else:
                    fail_count += 1
                    if fail_count >= 10:
                        with self._lock:
                            self._state.plc_online = False
                            self._state.last_error = "PLC 读寄存器无响应 (请确认升降台已上电)"
                        if self._last_logged_online is not False:
                            self._log(f"[升降台 PLC] {port} 无响应，请确认升降台已上电")
                            self._last_logged_online = False
                        self._close_plc()
                        time.sleep(1.0)
            except Exception as exc:
                with self._lock:
                    self._state.plc_online = False
                    self._state.last_error = str(exc)
                self._close_plc()
                time.sleep(1.0)

            dt = time.perf_counter() - t0
            if dt < poll_interval:
                time.sleep(poll_interval - dt)

    def _tcp_poll_loop(self) -> None:
        host = str(self.cfg.get("tcp_host", "192.168.1.100"))
        port = int(self.cfg.get("tcp_port", 502))
        sock = None
        try:
            sock = socket.create_connection((host, port), timeout=2.0)
            sock.settimeout(0.5)
            self._log(f"[升降台] 已连接 TCP 编码器 {host}:{port}")
            while not self._stop_evt.is_set():
                try:
                    raw = sock.recv(256).decode("utf-8", "ignore")
                    m = self._NUM_RE.search(raw)
                    if m:
                        val = float(m.group(0))
                        now = time.time()
                        with self._lock:
                            self._state.height_m = val
                            self._state.abs_height_mm = val * 1000.0
                            self._state.plc_online = True
                            self._state.last_update_ts = now
                            self._write_row_locked(now, val * 1000.0, val, self._state.phase, "tcp")
                except socket.timeout:
                    continue
        except Exception as exc:
            self._log(f"[升降台] TCP 编码器连接失败 ({exc})")
        finally:
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass
