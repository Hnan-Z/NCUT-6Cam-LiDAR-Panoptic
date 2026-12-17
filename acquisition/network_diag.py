# -*- coding: utf-8 -*-
"""Network interface, Velodyne HDL-32E, and Hikrobot MVS device diagnostics."""

from __future__ import annotations

import ipaddress
import json
import os
import socket
import subprocess
import sys
import time
from ctypes import POINTER, cast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class AdapterInfo:
    name: str
    description: str
    status: str
    link_speed: str
    ipv4: List[str] = field(default_factory=list)
    mac: str = ""


@dataclass
class MvsCameraInfo:
    index: int
    layer: str
    model: str
    serial: str
    user_name: str
    current_ip: str = ""
    subnet_mask: str = ""
    gateway: str = ""
    host_net_ip: str = ""
    subnet_ok: bool = True


@dataclass
class LidarProbeResult:
    detected: bool = False
    source_ip: str = ""
    source_port: int = 0
    packet_count: int = 0
    avg_payload_bytes: float = 0.0
    pps: float = 0.0
    error: str = ""


@dataclass
class DiagnosticReport:
    adapters: List[AdapterInfo] = field(default_factory=list)
    wired_adapter_present: bool = False
    wired_adapter_up: bool = False
    meta_tun_active: bool = False
    cameras: List[MvsCameraInfo] = field(default_factory=list)
    mvs_available: bool = False
    mvs_error: str = ""
    lidar: LidarProbeResult = field(default_factory=LidarProbeResult)
    suggestions: List[str] = field(default_factory=list)


def _int_to_ip(val: int) -> str:
    return f"{(val >> 24) & 0xFF}.{(val >> 16) & 0xFF}.{(val >> 8) & 0xFF}.{val & 0xFF}"


_DLL_DIR_HANDLES: List[Any] = []


def register_bundled_mvs_runtime() -> None:
    """Ensure bundled or installed MVS Win64_x64 runtime DLLs are discoverable by ctypes."""
    from config_loader import get_app_dir, get_bundle_dir

    dll_dirs: List[Path] = [
        get_app_dir() / "mvs_runtime",
        get_bundle_dir() / "mvs_runtime",
    ]
    env_dir = os.getenv("MVCAM_COMMON_RUNENV")
    if env_dir:
        dll_dirs.append(Path(env_dir) / "Win64_x64")
    dll_dirs.extend(
        [
            Path(r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64"),
            Path(r"C:\Program Files\Common Files\MVS\Runtime\Win64_x64"),
        ]
    )

    cur_path = os.environ.get("PATH", "")
    for d in dll_dirs:
        if d.is_dir() and (d / "MvCameraControl.dll").exists():
            ds = str(d)
            if ds not in cur_path:
                os.environ["PATH"] = ds + os.pathsep + os.environ.get("PATH", "")
                cur_path = os.environ["PATH"]
            if hasattr(os, "add_dll_directory"):
                try:
                    # Retain handle so Python GC never calls RemoveDllDirectory()!
                    _DLL_DIR_HANDLES.append(os.add_dll_directory(ds))
                except OSError:
                    pass
            break


def find_mvs_import_dir(configured_path: Optional[str] = None) -> Optional[Path]:
    from config_loader import get_app_dir, get_bundle_dir

    register_bundled_mvs_runtime()
    candidates: List[Path] = [
        get_app_dir() / "MvImport",
        get_bundle_dir() / "MvImport",
    ]
    if configured_path:
        candidates.append(Path(configured_path))
    env_dir = os.getenv("MVCAM_COMMON_RUNENV")
    if env_dir:
        candidates.append(Path(env_dir) / "Samples" / "Python" / "MvImport")
    candidates.extend(
        [
            Path(r"D:\MVS\Development\Samples\Python\MvImport"),
            Path(r"C:\Program Files (x86)\MVS\Development\Samples\Python\MvImport"),
            Path(r"C:\Program Files\MVS\Development\Samples\Python\MvImport"),
        ]
    )
    for c in candidates:
        if (c / "MvCameraControl_class.py").exists():
            return c
    return None


def inspect_windows_adapters() -> Tuple[List[AdapterInfo], bool, bool, bool]:
    """Query Windows network adapters & IPv4 addresses via PowerShell."""
    ps_script = r"""
$adapters = Get-NetAdapter -ErrorAction SilentlyContinue | ForEach-Object {
    $ips = @(Get-NetIPAddress -InterfaceIndex $_.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        ForEach-Object { "$($_.IPAddress)/$($_.PrefixLength)" })
    [PSCustomObject]@{
        Name = $_.Name
        Description = $_.InterfaceDescription
        Status = "$($_.Status)"
        LinkSpeed = "$($_.LinkSpeed)"
        Mac = "$($_.MacAddress)"
        IPv4 = $ips
    }
}
$pnp = @(Get-PnpDevice -Class Net -ErrorAction SilentlyContinue | Where-Object {
    $_.FriendlyName -match 'Ethernet|GbE|Gigabit|Realtek|Intel.*Ethernet|ASIX|USB.*LAN|以太网'
} | ForEach-Object {
    [PSCustomObject]@{ Name = $_.FriendlyName; Status = "$($_.Status)" }
})
[PSCustomObject]@{
    Adapters = @($adapters)
    WiredPnP = $pnp
} | ConvertTo-Json -Depth 4
"""
    adapters: List[AdapterInfo] = []
    wired_present = False
    wired_up = False
    meta_tun = False
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            errors="ignore",
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        raw = proc.stdout.strip()
        if not raw:
            return adapters, wired_present, wired_up, meta_tun
        data = json.loads(raw)
        for item in data.get("Adapters", []):
            name = str(item.get("Name", ""))
            desc = str(item.get("Description", ""))
            status = str(item.get("Status", ""))
            speed = str(item.get("LinkSpeed", ""))
            mac = str(item.get("Mac", ""))
            ipv4 = item.get("IPv4") or []
            if isinstance(ipv4, str):
                ipv4 = [ipv4]
            adapters.append(
                AdapterInfo(
                    name=name,
                    description=desc,
                    status=status,
                    link_speed=speed,
                    ipv4=ipv4,
                    mac=mac,
                )
            )
            low = f"{name} {desc}".lower()
            if any(k in low for k in ("ethernet", "以太网", "gbe", "gigabit", "realtek", "asix", "usb lan")):
                wired_present = True
                if status.lower() == "up":
                    wired_up = True
            if ("meta" in low or "wintun" in low or "clash" in low) and status.lower() == "up":
                meta_tun = True
    except Exception:
        pass
    return adapters, wired_present, wired_up, meta_tun


def probe_velodyne_udp(
    bind_ip: str = "0.0.0.0",
    port: int = 2368,
    duration_sec: float = 1.5,
) -> LidarProbeResult:
    """Listen briefly on UDP port 2368 to detect live Velodyne HDL-32E packets."""
    res = LidarProbeResult()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        except OSError:
            pass
        sock.bind((bind_ip, port))
        sock.settimeout(0.15)
        t0 = time.perf_counter()
        total_bytes = 0
        while time.perf_counter() - t0 < duration_sec:
            try:
                data, addr = sock.recvfrom(4096)
                res.packet_count += 1
                total_bytes += len(data)
                if not res.source_ip:
                    res.source_ip, res.source_port = addr[0], addr[1]
            except socket.timeout:
                continue
        elapsed = max(time.perf_counter() - t0, 1e-6)
        if res.packet_count > 0:
            res.detected = True
            res.avg_payload_bytes = total_bytes / res.packet_count
            res.pps = res.packet_count / elapsed
    except Exception as exc:
        res.error = str(exc)
    finally:
        sock.close()
    return res


def enumerate_mvs_cameras(mvs_sdk_path: Optional[str] = None) -> Tuple[bool, List[MvsCameraInfo], str]:
    """Enumerate Hikrobot MVS GigE & USB cameras."""
    mv_dir = find_mvs_import_dir(mvs_sdk_path)
    if not mv_dir:
        return False, [], "未找到海康 MVS Python SDK (MvImport 目录)"

    if str(mv_dir) not in sys.path:
        sys.path.insert(0, str(mv_dir))

    try:
        from MvCameraControl_class import (
            MV_CC_DEVICE_INFO,
            MV_CC_DEVICE_INFO_LIST,
            MV_GIGE_DEVICE,
            MV_USB_DEVICE,
            MvCamera,
        )
    except Exception as exc:
        return False, [], f"导入 MvCameraControl_class 失败: {exc}"

    cameras: List[MvsCameraInfo] = []
    initialized = False
    try:
        ret = MvCamera.MV_CC_Initialize()
        if ret == 0:
            initialized = True
        dev_list = MV_CC_DEVICE_INFO_LIST()
        ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, dev_list)
        if ret != 0:
            return True, [], f"MV_CC_EnumDevices 返回错误码: 0x{ret:08x}"

        for i in range(dev_list.nDeviceNum):
            info = cast(dev_list.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents
            if info.nTLayerType == MV_GIGE_DEVICE:
                g = info.SpecialInfo.stGigEInfo
                model = bytes(g.chModelName).split(b"\x00")[0].decode("utf-8", "ignore").strip()
                serial = bytes(g.chSerialNumber).split(b"\x00")[0].decode("utf-8", "ignore").strip()
                uname = bytes(g.chUserDefinedName).split(b"\x00")[0].decode("utf-8", "ignore").strip()
                cam_ip = _int_to_ip(g.nCurrentIp)
                mask = _int_to_ip(g.nCurrentSubNetMask)
                gw = _int_to_ip(g.nDefultGateWay)
                host_ip = _int_to_ip(g.nNetExport)
                subnet_ok = True
                try:
                    if mask and mask != "0.0.0.0" and host_ip != "0.0.0.0":
                        net_cam = ipaddress.IPv4Network(f"{cam_ip}/{mask}", strict=False)
                        subnet_ok = ipaddress.IPv4Address(host_ip) in net_cam
                except Exception:
                    subnet_ok = True
                cameras.append(
                    MvsCameraInfo(
                        index=i,
                        layer="GigE",
                        model=model,
                        serial=serial,
                        user_name=uname,
                        current_ip=cam_ip,
                        subnet_mask=mask,
                        gateway=gw,
                        host_net_ip=host_ip,
                        subnet_ok=subnet_ok,
                    )
                )
            elif info.nTLayerType == MV_USB_DEVICE:
                u = info.SpecialInfo.stUsb3VInfo
                model = bytes(u.chModelName).split(b"\x00")[0].decode("utf-8", "ignore").strip()
                serial = bytes(u.chSerialNumber).split(b"\x00")[0].decode("utf-8", "ignore").strip()
                uname = bytes(u.chUserDefinedName).split(b"\x00")[0].decode("utf-8", "ignore").strip()
                cameras.append(
                    MvsCameraInfo(
                        index=i,
                        layer="USB3",
                        model=model,
                        serial=serial,
                        user_name=uname,
                    )
                )
        return True, cameras, ""
    except Exception as exc:
        return True, cameras, f"枚举相机异常: {exc}"
    finally:
        if initialized:
            try:
                MvCamera.MV_CC_Finalize()
            except Exception:
                pass


def run_diagnostics(
    mvs_sdk_path: Optional[str] = None,
    lidar_bind_ip: str = "0.0.0.0",
    lidar_port: int = 2368,
    probe_sec: float = 1.5,
) -> DiagnosticReport:
    report = DiagnosticReport()
    (
        report.adapters,
        report.wired_adapter_present,
        report.wired_adapter_up,
        report.meta_tun_active,
    ) = inspect_windows_adapters()

    report.mvs_available, report.cameras, report.mvs_error = enumerate_mvs_cameras(mvs_sdk_path)
    report.lidar = probe_velodyne_udp(lidar_bind_ip, lidar_port, probe_sec)

    if not report.wired_adapter_present:
        report.suggestions.append(
            "未检测到在线的有线以太网卡（如 Realtek 2.5GbE / USB-RJ45）。请检查网线/交换机供电、设备管理器中的网卡是否启用，或重新插拔网口/扩展坞。"
        )
    elif not report.wired_adapter_up:
        report.suggestions.append(
            "检测到有线网卡但链路处于 Disconnected 状态，请确认交换机及雷达/相机已上电、网线连接牢固。"
        )

    all_ips = [ip.split("/")[0] for a in report.adapters for ip in a.ipv4]
    if not any(ip.startswith("192.168.0.") for ip in all_ips) and not report.lidar.detected:
        report.suggestions.append(
            "未在有线网卡上发现 192.168.0.x 静态 IP（Velodyne HDL-32E 默认 IP 为 192.168.0.200）。建议将连接设备的有线网卡设为 192.168.0.100 / 255.255.255.0（若海康相机也在同交换机下，可为其分配 192.168.0.201~206 或添加同网段副 IP）。"
        )

    if report.meta_tun_active:
        report.suggestions.append(
            "当前检测到 Meta / Clash TUN 虚拟网卡处于启用状态，可能干扰局域网 UDP 广播（2368）或 GigE Vision 设备发现；如扫描不到设备，建议先关闭代理 TUN 模式或放行 192.168.0.0/16。"
        )

    for cam in report.cameras:
        if cam.layer == "GigE" and not cam.subnet_ok:
            report.suggestions.append(
                f"相机 {cam.serial} ({cam.current_ip}) 与主机网卡 ({cam.host_net_ip}) 不在同一子网，请使用 MVS IP Configurator 或本工具修改同网段 IP。"
            )

    if not report.lidar.detected:
        report.suggestions.append(
            f"UDP 端口 {lidar_port} 暂未收到 Velodyne 数据包。请检查 Windows 防火墙是否放行 Python/UDP {lidar_port}，以及雷达电源是否开启。"
        )

    return report


def format_report(report: DiagnosticReport) -> str:
    lines: List[str] = []
    lines.append("================ 设备与网络诊断报告 ================")
    lines.append("[1] 当前网络适配器:")
    if not report.adapters:
        lines.append("  (未获取到活动网卡)")
    for a in report.adapters:
        ips = ", ".join(a.ipv4) if a.ipv4 else "无 IPv4"
        lines.append(f"  - {a.name} | {a.description} | 状态={a.status} | 速率={a.link_speed} | IP={ips}")

    lines.append("")
    lines.append("[2] Velodyne HDL-32E 激光雷达 (UDP 2368):")
    if report.lidar.detected:
        lines.append(
            f"  [在线] 来源={report.lidar.source_ip}:{report.lidar.source_port} | "
            f"收到 {report.lidar.packet_count} 包 ({report.lidar.pps:.1f} pkt/s) | "
            f"平均包长={report.lidar.avg_payload_bytes:.0f} B"
        )
    else:
        err = f" ({report.lidar.error})" if report.lidar.error else ""
        lines.append(f"  [未检测到数据流]{err}")

    lines.append("")
    lines.append("[3] 海康机器人 MVS 工业相机:")
    if not report.mvs_available:
        lines.append(f"  [SDK 不可用] {report.mvs_error}")
    elif report.mvs_error:
        lines.append(f"  [错误] {report.mvs_error}")
    elif not report.cameras:
        lines.append("  [未发现相机] 枚举数量 = 0")
    else:
        lines.append(f"  [发现 {len(report.cameras)} 台相机]")
        for c in report.cameras:
            sub_flag = "子网正常" if c.subnet_ok else "子网不匹配!"
            if c.layer == "GigE":
                lines.append(
                    f"  - [{c.index}] {c.model} | SN={c.serial} | IP={c.current_ip}/{c.subnet_mask} | 主机口={c.host_net_ip} ({sub_flag})"
                )
            else:
                lines.append(f"  - [{c.index}] {c.layer} {c.model} | SN={c.serial}")

    if report.suggestions:
        lines.append("")
        lines.append("[4] 排查建议:")
        for idx, s in enumerate(report.suggestions, 1):
            lines.append(f"  {idx}. {s}")
    lines.append("====================================================")
    return "\n".join(lines)


if __name__ == "__main__":
    from config_loader import load_config

    cfg = load_config()
    rep = run_diagnostics(
        mvs_sdk_path=cfg.get("mvs_sdk_path"),
        lidar_bind_ip=cfg["lidar"].get("bind_ip", "0.0.0.0"),
        lidar_port=int(cfg["lidar"].get("data_port", 2368)),
    )
    print(format_report(rep))
