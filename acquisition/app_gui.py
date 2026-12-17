# -*- coding: utf-8 -*-
"""PyQt5 Multimodal Data Acquisition Workstation (Velodyne HDL-32E + 6x Hikrobot MVS + Lift)."""

from __future__ import annotations

import argparse
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from config_loader import load_config, save_config
from exporter import export_synchronized_session
from network_diag import format_report, run_diagnostics
from sync_coordinator import AcquisitionCoordinator


class LidarBevWidget(QWidget):
    """Lightweight 2D bird's-eye-view live radar display for Velodyne HDL-32E."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(300, 260)
        self._pts = np.empty((0, 4), dtype=np.float32)
        self._range_m = 15.0
        self._status_text = "LiDAR 离线 (等待 UDP 2368)"
        self._ring_warn_text = ""
        self._ring_warn_color = "#7ee787"

    def update_scan(
        self,
        pts: np.ndarray,
        status_text: str,
        active_rings: int = 0,
        scan_points_est: int = 0,
        online: bool = False,
    ) -> None:
        self._pts = pts
        self._status_text = status_text
        if not online:
            self._ring_warn_text = ""
        elif active_rings >= 24:
            self._ring_warn_text = f"激光线束健康: {active_rings}/32 线 (~{scan_points_est:,} 点/圈)"
            self._ring_warn_color = "#7ee787"
        elif active_rings > 0:
            self._ring_warn_text = f"⚠ 低温/起雾预警: 仅 {active_rings}/32 线有效 (~{scan_points_est:,} 点/圈)"
            self._ring_warn_color = "#ff7b72" if active_rings < 12 else "#f0b429"
        else:
            self._ring_warn_text = "等待激光回波..."
            self._ring_warn_color = "#f0b429"
        self.update()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta > 0:
            self._range_m = max(3.0, self._range_m * 0.85)
        else:
            self._range_m = min(60.0, self._range_m * 1.18)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, QColor("#11161d"))

        cx, cy = w // 2, h // 2
        radius_px = min(w, h) * 0.44
        scale = radius_px / max(self._range_m, 1.0)

        # Concentric range rings
        ring_pen = QPen(QColor("#243140"), 1)
        painter.setPen(ring_pen)
        for frac in (0.25, 0.5, 0.75, 1.0):
            r = int(radius_px * frac)
            painter.drawEllipse(cx - r, cy - r, r * 2, r * 2)
            painter.drawText(cx + 4, cy - r + 12, f"{self._range_m * frac:.1f}m")
        painter.drawLine(cx - int(radius_px), cy, cx + int(radius_px), cy)
        painter.drawLine(cx, cy - int(radius_px), cx, cy + int(radius_px))

        # Plot points (subsample if dense)
        pts = self._pts
        if pts.shape[0] > 0:
            step = max(1, pts.shape[0] // 4000)
            sub = pts[::step]
            xs = cx + (sub[:, 0] * scale).astype(np.int32)
            ys = cy - (sub[:, 1] * scale).astype(np.int32)
            zs = sub[:, 2]
            in_b = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            xs, ys, zs = xs[in_b], ys[in_b], zs[in_b]
            for x, y, z in zip(xs, ys, zs):
                # Color ramp by height Z (-1.5m .. +3.5m)
                t = max(0.0, min(1.0, (float(z) + 1.5) / 5.0))
                col = QColor(int(40 + 210 * t), int(220 - 80 * abs(t - 0.5)), int(240 * (1.0 - t)))
                painter.setPen(col)
                painter.drawPoint(int(x), int(y))

        # Sensor origin
        painter.setPen(QPen(QColor("#ff5555"), 4))
        painter.drawPoint(cx, cy)

        # HUD header
        painter.setPen(QColor("#d8e4f0"))
        painter.setFont(QFont("Consolas", 9))
        painter.drawText(10, 18, self._status_text)
        if self._ring_warn_text:
            painter.setPen(QColor(self._ring_warn_color))
            painter.drawText(10, 36, self._ring_warn_text)
        painter.setPen(QColor("#d8e4f0"))
        painter.drawText(10, h - 10, f"量程: ±{self._range_m:.1f}m (滚轮缩放) | 预览点数: {pts.shape[0]}")
        painter.end()


class CameraTileWidget(QFrame):
    """Displays one camera's live preview and telemetry badge; double-click to enlarge for lens focusing."""

    double_clicked = pyqtSignal(str)

    def __init__(self, title: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._serial = ""
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet("QFrame { background-color: #161c24; border: 1px solid #2b3645; border-radius: 4px; }")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(3)

        self.header = QLabel(title)
        self.header.setStyleSheet("color: #cfe3ff; font-weight: bold; font-size: 11px; border: none;")
        layout.addWidget(self.header)

        self.img_label = QLabel("未连接")
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setMinimumSize(240, 160)
        self.img_label.setStyleSheet("background-color: #0d1117; color: #6c7a89; border: none;")
        layout.addWidget(self.img_label, stretch=1)

        self.footer = QLabel("FPS: -- | 录制: 0 帧 | 丢包: 0")
        self.footer.setStyleSheet("color: #9bb0c7; font-size: 10px; border: none;")
        layout.addWidget(self.footer)

    def mouseDoubleClickEvent(self, event) -> None:
        if self._serial:
            self.double_clicked.emit(self._serial)
        super().mouseDoubleClickEvent(event)

    def set_frame(self, title: str, footer: str, bgr: Optional[np.ndarray], recording: bool = False, serial: str = "") -> None:
        self._serial = serial
        self.header.setText(title)
        self.footer.setText(footer)
        border = "#e74c3c" if recording else "#2b3645"
        self.setStyleSheet(f"QFrame {{ background-color: #161c24; border: 1px solid {border}; border-radius: 4px; }}")
        if bgr is None:
            return
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self.img_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.img_label.setPixmap(pix)

    def set_offline(self, slot_name: str) -> None:
        self._serial = ""
        self.header.setText(f"{slot_name} (离线)")
        self.img_label.clear()
        self.img_label.setText("未连接")
        self.footer.setText("FPS: -- | 录制: 0 帧 | 丢包: 0")
        self.setStyleSheet("QFrame { background-color: #161c24; border: 1px solid #2b3645; border-radius: 4px; }")


class FocusAssistDialog(QDialog):
    """Enlarged single-camera live view with real-time Laplacian sharpness score for manual lens focusing."""

    def __init__(self, serial: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.serial = serial
        self.setWindowTitle(f"单路放大调焦助手 - {serial} (拧动镜头对焦环使清晰度数值最大)")
        self.resize(1040, 760)
        lay = QVBoxLayout(self)
        self.lbl_score = QLabel("清晰度评分: --")
        self.lbl_score.setStyleSheet("font-family: Consolas; font-size: 18px; font-weight: bold; color: #7ee787;")
        lay.addWidget(self.lbl_score)
        self.lbl_img = QLabel("等待画面...")
        self.lbl_img.setAlignment(Qt.AlignCenter)
        self.lbl_img.setStyleSheet("background-color: #0d1117;")
        lay.addWidget(self.lbl_img, stretch=1)

    def update_view(self, title: str, sharpness: float, bgr: Optional[np.ndarray]) -> None:
        qual = "清晰 ✓" if sharpness >= 120 else ("略糊" if sharpness >= 35 else "严重失焦! 请拧镜头对焦环")
        col = "#7ee787" if sharpness >= 120 else ("#f0b429" if sharpness >= 35 else "#ff7b72")
        self.lbl_score.setStyleSheet(f"font-family: Consolas; font-size: 18px; font-weight: bold; color: {col};")
        self.lbl_score.setText(f"{title}  |  清晰度评分: {sharpness:.1f}  ({qual})")
        if bgr is not None:
            rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
            pix = QPixmap.fromImage(qimg).scaled(self.lbl_img.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.lbl_img.setPixmap(pix)


class DiagnosticDialog(QDialog):
    def __init__(self, text: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("网络与设备诊断报告")
        self.resize(760, 520)
        layout = QVBoxLayout(self)
        box = QTextEdit()
        box.setReadOnly(True)
        box.setFont(QFont("Consolas", 10))
        box.setPlainText(text)
        layout.addWidget(box)
        btn = QPushButton("关闭")
        btn.clicked.connect(self.accept)
        layout.addWidget(btn)


class AcquisitionMainWindow(QMainWindow):
    log_signal = pyqtSignal(str)
    diag_signal = pyqtSignal(str)
    info_signal = pyqtSignal(str, str)
    connect_done_signal = pyqtSignal(bool)
    export_done_signal = pyqtSignal()
    calib_done_signal = pyqtSignal()

    def __init__(self, cfg_path: Optional[str] = None, simulate: bool = False) -> None:
        super().__init__()
        self.cfg_path = cfg_path
        self.cfg = load_config(cfg_path)
        self.simulate = simulate
        self.coordinator = AcquisitionCoordinator(self.cfg, simulate=simulate, log_cb=self._emit_log)
        self._sensors_started = False
        self._rec_start_mono = 0.0
        self._last_session_dir: Optional[Path] = None
        self._focus_dlg: Optional[FocusAssistDialog] = None
        self._rec_busy = False
        self._export_lock = threading.Lock()
        self._active_exports = 0
        self._export_threads: List[threading.Thread] = []
        self._last_disk_check = 0.0
        self._disk_free_gb: Optional[float] = None

        mode_tag = " [模拟模式]" if simulate else ""
        self.setWindowTitle(f"升降平台多模态全景数据采集系统 (Velodyne HDL-32E + 6×海康MVS){mode_tag}")
        self.resize(1520, 920)
        self._apply_dark_theme()
        self._build_ui()

        self.log_signal.connect(self._append_log)
        self.diag_signal.connect(self._show_diag_dialog)
        self.info_signal.connect(lambda title, msg: QMessageBox.information(self, title, msg))
        self.connect_done_signal.connect(self._on_connect_finished)
        self.export_done_signal.connect(self._on_export_finished)
        self.calib_done_signal.connect(lambda: self.btn_calib_snap.setEnabled(True))

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh_ui)
        self._timer.start(150)

        self._emit_log("系统已就绪。请先点击【网络/设备诊断】或【扫描并连接设备】。")
        if simulate:
            self._emit_log("当前处于 --simulate 离线模拟模式，可直接测试同步采集、PCAP/AVI 录制与 PLY/JPG 导出。")

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background-color: #0f141a; color: #e6edf3; font-family: "Microsoft YaHei", "Segoe UI"; }
            QGroupBox { border: 1px solid #2b3645; border-radius: 5px; margin-top: 8px; padding-top: 10px; font-weight: bold; color: #8ec5ff; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
            QPushButton { background-color: #1f2b38; border: 1px solid #384a5e; border-radius: 4px; padding: 6px 12px; color: #e6edf3; font-weight: bold; }
            QPushButton:hover { background-color: #2b3d50; }
            QPushButton:disabled { color: #5b6978; background-color: #151b22; }
            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit {
                background-color: #161d26; border: 1px solid #303d4d; border-radius: 3px; padding: 4px; color: #e6edf3;
            }
            """
        )

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(6)

        # ---- Top Toolbar ----
        toolbar = QHBoxLayout()
        self.btn_diag = QPushButton("🔍 网络/设备诊断")
        self.btn_diag.clicked.connect(self._on_run_diag)
        toolbar.addWidget(self.btn_diag)

        self.btn_connect = QPushButton("🔌 扫描并连接设备")
        self.btn_connect.clicked.connect(self._on_connect)
        toolbar.addWidget(self.btn_connect)

        self.btn_disconnect = QPushButton("⏏ 断开设备")
        self.btn_disconnect.setEnabled(False)
        self.btn_disconnect.clicked.connect(self._on_disconnect)
        toolbar.addWidget(self.btn_disconnect)

        toolbar.addSpacing(16)

        self.btn_record = QPushButton("⏺ 开始同步采集")
        self.btn_record.setEnabled(False)
        self.btn_record.setStyleSheet("QPushButton { background-color: #1b6b3a; border-color: #2ea043; } QPushButton:hover { background-color: #238636; }")
        self.btn_record.clicked.connect(self._on_toggle_record)
        toolbar.addWidget(self.btn_record)

        self.btn_calib_snap = QPushButton("📷 静态标定抓拍 (6图+点云)")
        self.btn_calib_snap.setEnabled(False)
        self.btn_calib_snap.clicked.connect(self._on_calib_snap)
        toolbar.addWidget(self.btn_calib_snap)

        self.btn_export = QPushButton("📦 导出/补导 PLY / JPG")
        self.btn_export.clicked.connect(self._on_export_session)
        toolbar.addWidget(self.btn_export)

        toolbar.addStretch(1)

        self.lbl_export_state = QLabel("")
        self.lbl_export_state.setStyleSheet("font-family: Consolas; font-size: 12px; font-weight: bold; color: #f0b429;")
        toolbar.addWidget(self.lbl_export_state)

        self.lbl_disk = QLabel("")
        self.lbl_disk.setStyleSheet("font-family: Consolas; font-size: 12px; color: #8b949e; margin-right: 10px;")
        toolbar.addWidget(self.lbl_disk)

        self.lbl_rec_timer = QLabel("状态: 待机 | 00:00:00")
        self.lbl_rec_timer.setStyleSheet("font-family: Consolas; font-size: 13px; font-weight: bold; color: #7ee787;")
        toolbar.addWidget(self.lbl_rec_timer)

        root_layout.addLayout(toolbar)

        # ---- Main Splitter ----
        splitter = QSplitter(Qt.Horizontal)
        root_layout.addWidget(splitter, stretch=1)

        # Left pane: 2x3 camera grid + LiDAR BEV preview
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)

        cam_grid = QGridLayout()
        cam_grid.setSpacing(6)
        self.cam_tiles: List[CameraTileWidget] = []
        for idx in range(6):
            tile = CameraTileWidget(f"Cam{idx + 1} (离线)")
            tile.double_clicked.connect(self._on_open_focus_dialog)
            self.cam_tiles.append(tile)
            cam_grid.addWidget(tile, idx // 3, idx % 3)
        left_layout.addLayout(cam_grid, stretch=3)

        # Bottom LiDAR live view + telemetry
        lidar_box = QGroupBox("Velodyne HDL-32E 实时俯视点云 (BEV) & 接收状态")
        lidar_lay = QVBoxLayout(lidar_box)
        self.lidar_widget = LidarBevWidget()
        lidar_lay.addWidget(self.lidar_widget)
        left_layout.addWidget(lidar_box, stretch=2)

        splitter.addWidget(left_widget)

        # Right pane: Config, Lift tracker, Log console
        right_widget = QWidget()
        right_widget.setMaximumWidth(420)
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(4, 0, 0, 0)
        right_layout.setSpacing(6)

        # 1. Storage group
        grp_store = QGroupBox("存储与会话设置")
        f_store = QFormLayout(grp_store)
        dir_row = QHBoxLayout()
        self.ed_root = QLineEdit(self.cfg["project_root"])
        btn_browse = QPushButton("浏览")
        btn_browse.clicked.connect(self._on_browse_root)
        dir_row.addWidget(self.ed_root)
        dir_row.addWidget(btn_browse)
        f_store.addRow("数据根目录:", dir_row)

        self.ed_tag = QLineEdit("")
        self.ed_tag.setPlaceholderText("留空则纯时间戳命名，如 20261216_135000")
        f_store.addRow("会话后缀(可选):", self.ed_tag)

        self.chk_auto_export = QCheckBox("停止后自动生成 lidar / CAM 帧帧对应文件")
        self.chk_auto_export.setChecked(bool(self.cfg.get("auto_export_on_stop", True)))
        f_store.addRow(self.chk_auto_export)
        right_layout.addWidget(grp_store)

        # 2. Sensor & Hardware Sync parameters group
        grp_param = QGroupBox("同步时序 & 1Gbps 带宽参数")
        f_param = QFormLayout(grp_param)

        self.cb_sync_mode = QComboBox()
        self.cb_sync_mode.addItems(["lidar_action", "external_line0", "continuous"])
        self.cb_sync_mode.setCurrentText(str(self.cfg.get("sync", {}).get("mode", "lidar_action")))
        self.cb_sync_mode.currentTextChanged.connect(self._update_bandwidth_label)
        f_param.addRow("时间同步模式:", self.cb_sync_mode)

        self.sp_divider = QSpinBox()
        self.sp_divider.setRange(1, 20)
        self.sp_divider.setValue(int(self.cfg.get("sync", {}).get("lidar_scan_divider", 5)))
        self.sp_divider.valueChanged.connect(self._update_bandwidth_label)
        f_param.addRow("雷达触发分频 (1/N圈):", self.sp_divider)

        self.sp_fps = QDoubleSpinBox()
        self.sp_fps.setRange(0.5, 10.0)
        self.sp_fps.setSingleStep(0.5)
        self.sp_fps.setValue(float(self.cfg["cameras"].get("target_fps", 2.0)))
        self.sp_fps.valueChanged.connect(self._update_bandwidth_label)
        f_param.addRow("连续模式帧率 (FPS):", self.sp_fps)

        self.lbl_bw = QLabel("带宽预算计算中...")
        self.lbl_bw.setWordWrap(True)
        self.lbl_bw.setStyleSheet("font-family: Consolas; font-size: 11px; color: #7ee787;")
        f_param.addRow("网口带宽评估:", self.lbl_bw)

        self.cb_exp_auto = QComboBox()
        self.cb_exp_auto.addItems(["Continuous", "Once", "Off"])
        self.cb_exp_auto.setCurrentText(str(self.cfg["cameras"].get("exposure_auto", "Continuous")))
        f_param.addRow("自动曝光模式:", self.cb_exp_auto)

        self.sp_exp = QDoubleSpinBox()
        self.sp_exp.setRange(50.0, 200000.0)
        self.sp_exp.setSingleStep(1000.0)
        self.sp_exp.setValue(float(self.cfg["cameras"].get("exposure_time_us", 15000.0)))
        f_param.addRow("手动曝光 (μs):", self.sp_exp)

        self.sp_bright = QSpinBox()
        self.sp_bright.setRange(20, 220)
        self.sp_bright.setSingleStep(5)
        self.sp_bright.setValue(int(self.cfg["cameras"].get("target_brightness", 70)))
        f_param.addRow("自动目标亮度 (20-220):", self.sp_bright)

        scpd_row = QHBoxLayout()
        self.chk_auto_scpd = QCheckBox("自动")
        self.chk_auto_scpd.setChecked(bool(self.cfg["cameras"].get("auto_gige_packet_delay", True)))
        self.sp_scpd = QSpinBox()
        self.sp_scpd.setRange(0, 60000)
        self.sp_scpd.setSingleStep(1000)
        self.sp_scpd.setValue(int(self.cfg["cameras"].get("gige_packet_delay", 20000)))
        self.sp_scpd.setEnabled(not self.chk_auto_scpd.isChecked())
        self.chk_auto_scpd.toggled.connect(lambda checked: self.sp_scpd.setEnabled(not checked))
        scpd_row.addWidget(self.chk_auto_scpd)
        scpd_row.addWidget(self.sp_scpd, stretch=1)
        f_param.addRow("GigE 包延迟 (GevSCPD):", scpd_row)

        self.cb_backend = QComboBox()
        self.cb_backend.addItems(["mvs_avi", "opencv_avi"])
        self.cb_backend.setCurrentText(str(self.cfg["cameras"].get("record_backend", "mvs_avi")))
        f_param.addRow("录像编码方式:", self.cb_backend)

        self.sp_lidar_port = QSpinBox()
        self.sp_lidar_port.setRange(1024, 65535)
        self.sp_lidar_port.setValue(int(self.cfg["lidar"].get("data_port", 2368)))
        f_param.addRow("LiDAR UDP 端口:", self.sp_lidar_port)

        btn_apply = QPushButton("应用并保存参数")
        btn_apply.clicked.connect(self._on_apply_params)
        f_param.addRow(btn_apply)
        right_layout.addWidget(grp_param)
        self._update_bandwidth_label()

        # 3. Lift height (XINJE PLC Modbus RTU / manual) group
        grp_lift = QGroupBox("升降台实时高度采集 (信捷 PLC / Δh)")
        lift_lay = QVBoxLayout(grp_lift)
        self.lbl_lift_state = QLabel("PLC 待连接 | 高度: 0.00 mm (Δh = 0.0000 m)")
        self.lbl_lift_state.setWordWrap(True)
        self.lbl_lift_state.setStyleSheet("font-family: Consolas; font-size: 12px; font-weight: bold; color: #79c0ff;")
        lift_lay.addWidget(self.lbl_lift_state)

        plc_row = QHBoxLayout()
        self.ed_com = QLineEdit(str(self.cfg.get("lift", {}).get("serial_port", "COM7")))
        self.ed_com.setMaximumWidth(76)
        btn_plc = QPushButton("连接/重连 PLC")
        btn_plc.clicked.connect(self._on_reconnect_plc)
        btn_tare = QPushButton("当前归零(Δh=0)")
        btn_tare.clicked.connect(lambda: self.coordinator.lift.tare_zero())
        btn_abs = QPushButton("绝对零点")
        btn_abs.clicked.connect(lambda: self.coordinator.lift.reset_zero_offset())
        plc_row.addWidget(QLabel("串口:"))
        plc_row.addWidget(self.ed_com)
        plc_row.addWidget(btn_plc)
        plc_row.addWidget(btn_tare)
        plc_row.addWidget(btn_abs)
        lift_lay.addLayout(plc_row)

        phase_grid = QGridLayout()
        b_up = QPushButton("⬆ 标记上升")
        b_up.clicked.connect(lambda: self.coordinator.lift.mark_phase("ascending"))
        b_top = QPushButton("⏸ 标记顶点")
        b_top.clicked.connect(lambda: self.coordinator.lift.mark_phase("top_hold"))
        b_dn = QPushButton("⬇ 标记下降")
        b_dn.clicked.connect(lambda: self.coordinator.lift.mark_phase("descending"))
        b_st = QPushButton("⏹ 标记停止")
        b_st.clicked.connect(lambda: self.coordinator.lift.mark_phase("stopped"))
        phase_grid.addWidget(b_up, 0, 0)
        phase_grid.addWidget(b_top, 0, 1)
        phase_grid.addWidget(b_dn, 1, 0)
        phase_grid.addWidget(b_st, 1, 1)
        lift_lay.addLayout(phase_grid)
        right_layout.addWidget(grp_lift)

        # 4. Log console
        grp_log = QGroupBox("系统运行日志")
        log_lay = QVBoxLayout(grp_log)
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setFont(QFont("Consolas", 9))
        self.txt_log.document().setMaximumBlockCount(1500)
        log_lay.addWidget(self.txt_log)
        right_layout.addWidget(grp_log, stretch=1)

        splitter.addWidget(right_widget)
        splitter.setSizes([1100, 410])

    def _emit_log(self, msg: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_signal.emit(f"[{stamp}] {msg}")

    def _append_log(self, line: str) -> None:
        self.txt_log.append(line)

    def _show_diag_dialog(self, text: str) -> None:
        self.btn_diag.setEnabled(True)
        dlg = DiagnosticDialog(text, self)
        dlg.exec_()

    def _on_browse_root(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择数据保存根目录", self.ed_root.text())
        if d:
            self.ed_root.setText(d)
            self._on_apply_params()

    def _update_bandwidth_label(self) -> None:
        from camera_manager import compute_bandwidth_budget

        mode = self.cb_sync_mode.currentText()
        fps = 10.0 / max(1, int(self.sp_divider.value())) if mode == "lidar_action" else float(self.sp_fps.value())
        n_cams = max(1, len(self.coordinator.cameras.get_all_stats())) or 6
        b = compute_bandwidth_budget(
            num_cameras=n_cams,
            fps=fps,
            nic_link_mbps=float(self.cfg["cameras"].get("nic_link_mbps", 1000)),
        )
        color = "#7ee787" if b["level"] == "OK" else ("#f0b429" if b["level"] == "WARN" else "#ff7b72")
        self.lbl_bw.setStyleSheet(f"font-family: Consolas; font-size: 11px; color: {color};")
        self.lbl_bw.setText(
            f"{n_cams}相机@{fps:.2f}Hz + 雷达 = {b['wire_total_mbps']}/{b['nic_link_mbps']:.0f} Mbps "
            f"({b['utilization_pct']}%, {b['level']})\n千兆安全上限≈{b['max_safe_fps']}Hz | 建议SCPD={b['recommended_scpd']}"
        )

    def _on_open_focus_dialog(self, serial: str) -> None:
        if self._focus_dlg is not None:
            try:
                self._focus_dlg.close()
            except Exception:
                pass
        self._focus_dlg = FocusAssistDialog(serial, self)
        self._focus_dlg.show()

    def _on_reconnect_plc(self) -> None:
        port = self.ed_com.text().strip().upper() or "COM7"
        self.cfg.setdefault("lift", {})["serial_port"] = port
        self.cfg["lift"]["mode"] = "xinje_modbus"
        save_config(self.cfg, self.cfg_path)
        self.coordinator.lift.reconfigure(self.cfg["lift"])
        self.coordinator.lift.start_monitoring()
        self._emit_log(f"正在连接信捷 PLC 高度串口 {port} (19200 8E1 D1000)...")

    def _on_apply_params(self) -> None:
        self.cfg["project_root"] = self.ed_root.text().strip()
        self.cfg["auto_export_on_stop"] = bool(self.chk_auto_export.isChecked())
        self.cfg.setdefault("sync", {})["mode"] = self.cb_sync_mode.currentText()
        self.cfg["sync"]["lidar_scan_divider"] = int(self.sp_divider.value())
        self.cfg["cameras"]["target_fps"] = float(self.sp_fps.value())
        self.cfg["cameras"]["exposure_auto"] = self.cb_exp_auto.currentText()
        self.cfg["cameras"]["exposure_time_us"] = float(self.sp_exp.value())
        self.cfg["cameras"]["target_brightness"] = int(self.sp_bright.value())
        self.cfg["cameras"]["auto_gige_packet_delay"] = bool(self.chk_auto_scpd.isChecked())
        self.cfg["cameras"]["gige_packet_delay"] = int(self.sp_scpd.value())
        self.cfg["cameras"]["record_backend"] = self.cb_backend.currentText()
        self.cfg["lidar"]["data_port"] = int(self.sp_lidar_port.value())
        save_config(self.cfg, self.cfg_path)
        self.coordinator.sync_cfg = self.cfg["sync"]
        self.coordinator.cameras.update_config(self.cfg["cameras"], self.cfg["sync"])
        self._update_bandwidth_label()
        scpd_mode = "自动SCPD" if self.chk_auto_scpd.isChecked() else f"手动SCPD={self.sp_scpd.value()}"
        self._emit_log(
            f"参数已应用: 同步={self.cfg['sync']['mode']} 分频=1/{self.cfg['sync']['lidar_scan_divider']} ({scpd_mode})"
        )

    def _on_run_diag(self) -> None:
        self.btn_diag.setEnabled(False)
        self._emit_log("正在检测本机网卡、Velodyne UDP 2368 与海康 MVS 相机...")

        def _worker() -> None:
            rep = run_diagnostics(
                mvs_sdk_path=self.cfg.get("mvs_sdk_path"),
                lidar_bind_ip=self.cfg["lidar"].get("bind_ip", "0.0.0.0"),
                lidar_port=int(self.sp_lidar_port.value()),
                probe_sec=1.5,
            )
            txt = format_report(rep)
            self.diag_signal.emit(txt)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_connect(self) -> None:
        self._on_apply_params()
        self.btn_connect.setEnabled(False)
        self._emit_log("正在扫描并连接雷达与全部相机...")

        def _worker() -> None:
            ok = False
            try:
                res = self.coordinator.start_sensors()
                self._sensors_started = True
                ok = True
                self._emit_log(
                    f"设备连接完成: 相机发现 {res['cameras_discovered']} 台 / 已连 {res['cameras_connected']} 台 | LiDAR 监听 UDP {res['lidar_port']}"
                )
            except Exception as exc:
                self._emit_log(f"[错误] 连接设备失败: {exc}")
            finally:
                self.connect_done_signal.emit(ok)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_connect_finished(self, ok: bool) -> None:
        if ok:
            self.btn_disconnect.setEnabled(True)
            self.btn_record.setEnabled(True)
            self.btn_calib_snap.setEnabled(True)
            self._update_bandwidth_label()
        else:
            self.btn_connect.setEnabled(True)

    def _on_disconnect(self) -> None:
        if self.coordinator.is_recording:
            self._on_toggle_record()
        self.coordinator.stop_sensors()
        self._sensors_started = False
        self.btn_connect.setEnabled(True)
        self.btn_disconnect.setEnabled(False)
        self.btn_record.setEnabled(False)
        self.btn_calib_snap.setEnabled(False)
        for idx, tile in enumerate(self.cam_tiles):
            tile.set_offline(f"Cam{idx + 1}")
        self._emit_log("已断开全部设备。")

    def _check_disk_free_gb(self, path_str: str) -> Optional[float]:
        try:
            p = Path(path_str)
            probe = p if p.exists() else p.parent
            while not probe.exists() and probe.parent != probe:
                probe = probe.parent
            usage = shutil.disk_usage(str(probe))
            return usage.free / (1024 ** 3)
        except Exception:
            return None

    def _on_toggle_record(self) -> None:
        if self._rec_busy:
            return
        if not self.coordinator.is_recording:
            # Always sync current root directory & auto-export toggle from UI before starting
            root_str = self.ed_root.text().strip()
            if root_str:
                self.cfg["project_root"] = root_str
            self.cfg["auto_export_on_stop"] = bool(self.chk_auto_export.isChecked())

            # Disk space safety check
            free_gb = self._check_disk_free_gb(self.cfg["project_root"])
            if free_gb is not None and free_gb < 0.5:
                QMessageBox.critical(
                    self, "磁盘空间不足", f"目标磁盘剩余空间仅 {free_gb:.2f} GB (< 0.5 GB)，无法开始录制！\n请清理磁盘或更换存储目录。"
                )
                return
            if free_gb is not None and free_gb < 2.0:
                ans = QMessageBox.warning(
                    self,
                    "磁盘空间偏低",
                    f"目标磁盘剩余空间仅 {free_gb:.2f} GB，录制较长时间可能写满。\n是否仍要继续开始采集？",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if ans != QMessageBox.Yes:
                    return

            # Sensor health check before recording
            lstat = self.coordinator.lidar.get_stats()
            cstats = self.coordinator.cameras.get_all_stats()
            warns = []
            if not lstat.online:
                warns.append("• Velodyne 雷达当前离线 (未收到 UDP 2368 数据)")
            elif 0 < lstat.active_rings < 16:
                warns.append(f"• Velodyne 雷达仅检测到 {lstat.active_rings}/32 有效线束（可能低温冷漂或光学窗起雾！）")
            if len(cstats) == 0:
                warns.append("• 当前未连接任何相机 (0 台)")
            if warns:
                ans = QMessageBox.warning(
                    self,
                    "设备状态提醒",
                    "检测到以下设备异常：\n\n" + "\n".join(warns) + "\n\n是否仍要继续录制？",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                )
                if ans != QMessageBox.Yes:
                    return

            self._rec_busy = True
            self.btn_record.setEnabled(False)
            QApplication.processEvents()
            try:
                sdir = self.coordinator.start_recording(self.ed_tag.text())
                self._last_session_dir = sdir
                self._rec_start_mono = time.perf_counter()
                self.btn_record.setText("⏹ 停止同步采集")
                self.btn_record.setStyleSheet(
                    "QPushButton { background-color: #b62324; border-color: #f85149; } QPushButton:hover { background-color: #da3633; }"
                )
                self.btn_calib_snap.setEnabled(False)
            except Exception as exc:
                QMessageBox.critical(self, "启动采集失败", str(exc))
            finally:
                self._rec_busy = False
                self.btn_record.setEnabled(True)
        else:
            self._rec_busy = True
            self.btn_record.setEnabled(False)
            self.btn_record.setText("⏳ 正在安全落盘...")
            QApplication.processEvents()
            try:
                sdir = self.coordinator.stop_recording()
                if sdir:
                    self._last_session_dir = sdir
                self.btn_record.setText("⏺ 开始同步采集")
                self.btn_record.setStyleSheet(
                    "QPushButton { background-color: #1b6b3a; border-color: #2ea043; } QPushButton:hover { background-color: #238636; }"
                )
                self.btn_calib_snap.setEnabled(True)
                if sdir and self.chk_auto_export.isChecked():
                    self._run_export_async(sdir)
            finally:
                self._rec_busy = False
                self.btn_record.setEnabled(True)

    def _on_export_finished(self) -> None:
        with self._export_lock:
            self._active_exports = max(0, self._active_exports - 1)
            rem = self._active_exports
            self._export_threads = [t for t in self._export_threads if t.is_alive()]
        if rem == 0:
            self.btn_export.setEnabled(True)
            self.lbl_export_state.setText("")
        else:
            self.lbl_export_state.setText(f"⏳ 后台导出中 (剩余 {rem} 项，请勿关闭窗口)")

    def _run_export_async(self, sdir: Path | str, popup: bool = False) -> None:
        with self._export_lock:
            self._active_exports += 1
            rem = self._active_exports
        self.btn_export.setEnabled(False)
        self.lbl_export_state.setText(f"⏳ 后台导出中 (剩余 {rem} 项，请勿关闭窗口)")
        self._emit_log(f"正在后台并行导出 lidar/ 与 CAM/ 帧帧对应文件 -> {sdir}")

        def _worker() -> None:
            try:
                summary = export_synchronized_session(
                    sdir, output_root=sdir, scan_stride=1, max_time_diff_ms=250.0, log_cb=self._emit_log
                )
                if popup:
                    self.info_signal.emit(
                        "帧帧对应导出完成",
                        f"保存目录: {sdir}\n"
                        f"lidar/: {summary['exported_scans']} 帧 .ply\n"
                        f"CAM/: {summary['exported_images']} 张同名 .jpg\n"
                        f"索引表: {summary['sync_csv']}",
                    )
            except Exception as exc:
                self._emit_log(f"[导出错误] {exc}")
            finally:
                self.export_done_signal.emit()

        # Non-daemon thread ensures OS/Python never abruptly kills an active export mid-write!
        t = threading.Thread(target=_worker, name="SessionExporter", daemon=False)
        with self._export_lock:
            self._export_threads.append(t)
        t.start()

    def _on_calib_snap(self) -> None:
        self.btn_calib_snap.setEnabled(False)
        self._emit_log("正在执行静态标定同步抓拍（6路高分图 + 1帧点云）...")

        def _worker() -> None:
            try:
                meta = self.coordinator.capture_calibration_pair(lidar_burst_sec=0.6)
                self.info_signal.emit(
                    "静态标定抓拍完成",
                    f"已保存至:\n{Path(meta['pcap_path']).parent}\n点云点数: {meta['ply_points']}",
                )
            except Exception as exc:
                self._emit_log(f"[错误] 标定抓拍失败: {exc}")
            finally:
                self.calib_done_signal.emit()

        threading.Thread(target=_worker, daemon=True).start()

    def _on_export_session(self) -> None:
        start_dir = str(self._last_session_dir or self.cfg["project_root"])
        sdir = QFileDialog.getExistingDirectory(self, "选择已录制的会话目录导出 lidar / CAM", start_dir)
        if not sdir:
            return
        self._run_export_async(sdir, popup=True)

    def _refresh_ui(self) -> None:
        try:
            self._refresh_ui_inner()
        except Exception as exc:
            self._emit_log(f"[界面刷新异常] {exc}")

    def _refresh_ui_inner(self) -> None:
        # 1. Recording timer & Lift status
        if self.coordinator.is_recording:
            el = int(time.perf_counter() - self._rec_start_mono)
            h, rem = divmod(el, 3600)
            m, s = divmod(rem, 60)
            self.lbl_rec_timer.setText(f"● 录制中 | {h:02d}:{m:02d}:{s:02d}")
            self.lbl_rec_timer.setStyleSheet("font-family: Consolas; font-size: 13px; font-weight: bold; color: #ff7b72;")
        else:
            self.lbl_rec_timer.setText("状态: 待机 | 00:00:00")
            self.lbl_rec_timer.setStyleSheet("font-family: Consolas; font-size: 13px; font-weight: bold; color: #7ee787;")

        lst = self.coordinator.lift.get_state()
        if lst.plc_online:
            self.lbl_lift_state.setStyleSheet("font-family: Consolas; font-size: 12px; font-weight: bold; color: #7ee787;")
            self.lbl_lift_state.setText(
                f"● PLC 在线 ({lst.port}) | 高度: {lst.abs_height_mm:.2f} mm | Δh: {lst.height_m:.4f} m | {lst.phase}"
            )
        else:
            self.lbl_lift_state.setStyleSheet("font-family: Consolas; font-size: 12px; font-weight: bold; color: #f0b429;")
            self.lbl_lift_state.setText(
                f"○ PLC 未连接 ({lst.port}) | Δh: {lst.height_m:.4f} m | {lst.phase}"
            )

        # 1b. Periodic disk space indicator (every 5s)
        now_m = time.perf_counter()
        if (now_m - self._last_disk_check) >= 5.0:
            self._last_disk_check = now_m
            self._disk_free_gb = self._check_disk_free_gb(self.ed_root.text().strip() or self.cfg["project_root"])
            if self._disk_free_gb is not None:
                d_col = "#ff7b72" if self._disk_free_gb < 2.0 else ("#f0b429" if self._disk_free_gb < 10.0 else "#8b949e")
                self.lbl_disk.setStyleSheet(f"font-family: Consolas; font-size: 12px; color: {d_col}; margin-right: 10px;")
                self.lbl_disk.setText(f"磁盘剩余: {self._disk_free_gb:.1f} GB")

        # 2. LiDAR BEV preview
        lstat = self.coordinator.lidar.get_stats()
        if lstat.online:
            rec_str = f" | 录制 {lstat.recorded_packets} 包 ({lstat.recorded_bytes/1048576:.1f} MB, {lstat.recorded_scans} 帧)" if lstat.recording else ""
            status_txt = f"在线 {lstat.source_ip} | {lstat.pps:.0f} pkt/s | {lstat.scan_hz:.1f} Hz{rec_str}"
        else:
            status_txt = f"等待 Velodyne UDP {self.coordinator.lidar.data_port} 数据流..."
        self.lidar_widget.update_scan(
            self.coordinator.lidar.get_latest_preview_points(),
            status_txt,
            active_rings=lstat.active_rings,
            scan_points_est=lstat.scan_points_est,
            online=lstat.online,
        )

        # 3. Camera grid preview
        cstats = self.coordinator.cameras.get_all_stats()
        previews = self.coordinator.cameras.get_preview_frames()
        for idx, tile in enumerate(self.cam_tiles):
            if idx < len(cstats):
                cs = cstats[idx]
                title = f"{cs.slot} | {cs.serial} | {cs.ip} ({cs.width}×{cs.height})"
                footer = f"FPS:{cs.fps:.1f} | PTP:{cs.ptp_status} | 锐度:{cs.sharpness:.0f} | 录:{cs.recorded_frames}帧 | 丢包:{cs.lost_packets}"
                frame = previews.get(cs.serial)
                tile.set_frame(title, footer, frame, recording=cs.recording, serial=cs.serial)
                if self._focus_dlg is not None and self._focus_dlg.isVisible() and self._focus_dlg.serial == cs.serial:
                    self._focus_dlg.update_view(f"{cs.slot} ({cs.serial})", cs.sharpness, frame)
            else:
                tile.set_offline(f"Cam{idx + 1}")

    def closeEvent(self, event) -> None:
        if self.coordinator.is_recording:
            ans = QMessageBox.question(
                self,
                "正在录制中",
                "当前仍在同步采集中，确定要停止录制并退出吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                event.ignore()
                return
            self.coordinator.stop_recording()

        with self._export_lock:
            rem = self._active_exports
            live_threads = [t for t in self._export_threads if t.is_alive()]

        if rem > 0 or live_threads:
            ans = QMessageBox.question(
                self,
                "后台导出尚未完成",
                f"当前还有 {max(rem, len(live_threads))} 项同步数据导出正在写入 lidar/ 与 CAM/。\n\n"
                "建议点【No】等待几秒导出完成后再关闭（避免目录半成品）。\n"
                "若点【Yes】，程序将在后台等待导出安全写完后自动退出。",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                event.ignore()
                return
            self.lbl_export_state.setText("⏳ 正在等待导出安全写完...")
            QApplication.processEvents()
            for t in live_threads:
                t.join(timeout=60.0)

        self._timer.stop()
        self.coordinator.stop_sensors()
        event.accept()


def main() -> int:
    # PyInstaller --windowed sets sys.stdout/sys.stderr to None; guard against any library writing to them
    import io
    import traceback
    from config_loader import get_app_dir

    if sys.stdout is None:
        sys.stdout = io.StringIO()
    if sys.stderr is None:
        sys.stderr = io.StringIO()

    def _excepthook(exc_type, exc_val, exc_tb) -> None:
        msg = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))
        try:
            with (get_app_dir() / "app_error.log").open("a", encoding="utf-8") as fp:
                fp.write(f"\n=== {datetime.now().isoformat()} ===\n{msg}\n")
        except Exception:
            pass

    sys.excepthook = _excepthook

    if hasattr(threading, "excepthook"):
        def _thread_excepthook(args) -> None:
            _excepthook(args.exc_type, args.exc_value, args.exc_traceback)

        threading.excepthook = _thread_excepthook

    parser = argparse.ArgumentParser(description="Multimodal Lift Acquisition Workstation GUI")
    parser.add_argument("--config", default=None, help="Path to config.json")
    parser.add_argument("--simulate", action="store_true", help="Run with simulated HDL-32E and 6x cameras")
    args, _ = parser.parse_known_args()

    app = QApplication(sys.argv)
    win = AcquisitionMainWindow(cfg_path=args.config, simulate=args.simulate)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
