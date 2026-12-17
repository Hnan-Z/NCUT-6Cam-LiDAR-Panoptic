# -*- coding: utf-8 -*-
"""Configuration loader and directory management (supports both source & PyInstaller frozen exe)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict


def get_app_dir() -> Path:
    """Return directory containing the .exe (when frozen) or source scripts."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def get_bundle_dir() -> Path:
    """Return PyInstaller internal bundle dir (_MEIPASS) or source dir."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


DEFAULT_CONFIG_PATH = get_app_dir() / "config.json"


def load_config(path: Path | str | None = None) -> Dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        # Fallback to bundled default config on first run
        bundled = get_bundle_dir() / "config.json"
        if bundled.exists():
            cfg_path = bundled
    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_config(cfg: Dict[str, Any], path: Path | str | None = None) -> None:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def ensure_project_layout(project_root: Path | str) -> Dict[str, Path]:
    """Ensure the clean root acquisition directory exists (falls back to <app_dir>/data if drive missing)."""
    root = Path(project_root)
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError:
        root = get_app_dir() / "交通场景数据采集"
        root.mkdir(parents=True, exist_ok=True)
    return {
        "root": root,
        "raw_sessions": root,
        "calib_snapshots": root / "calib_snapshots",
    }
