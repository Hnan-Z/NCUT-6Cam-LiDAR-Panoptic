"""
Interactive 3D Open3D Viewer for SemanticKITTI-6Cam Panoptic Point Clouds.

Hotkeys inside the 3D window:
  [1] 6-Camera RGB Mapped Point Cloud
  [2] 3D Semantic Segmentation (Stuff + Things)
  [3] 3D Panoptic Segmentation (Distinct Global Instance Colors)
  [4] 3D Instances Only (Dark Background + Vivid Instances)
  [B] Toggle 3D Instance Bounding Boxes
"""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

from panoptic_3d_pipeline import build_bboxes_lineset


def launch_viewer(output_dir: str | Path) -> None:
    out_dir = Path(output_dir)
    ply_dir = out_dir / "sequences" / "00" / "panoptic_ply"

    p_rgb = ply_dir / "global_360_rgb.ply"
    p_sem = ply_dir / "global_360_semantic.ply"
    p_pano = ply_dir / "global_360_panoptic.ply"
    p_inst = ply_dir / "global_360_instance.ply"
    p_meta = ply_dir / "global_360_instances.json"

    if not p_pano.exists():
        raise FileNotFoundError(f"Global panoptic PLY not found in {ply_dir}")

    pcd = o3d.io.read_point_cloud(str(p_pano))
    cols = {
        "rgb": np.asarray(o3d.io.read_point_cloud(str(p_rgb)).colors).copy(),
        "sem": np.asarray(o3d.io.read_point_cloud(str(p_sem)).colors).copy(),
        "pano": np.asarray(pcd.colors).copy(),
        "inst": np.asarray(o3d.io.read_point_cloud(str(p_inst)).colors).copy(),
    }
    meta = json.loads(p_meta.read_text(encoding="utf-8")) if p_meta.exists() else []
    bboxes = build_bboxes_lineset(meta)
    state = {"show_boxes": True, "mode": "pano"}

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(
        window_name="KITTI-6Cam 3D Panoptic Viewer  |  [1]RGB [2]Semantic [3]Panoptic [4]Instances [B]BBoxes",
        width=1440,
        height=900,
    )
    opt = vis.get_render_option()
    opt.background_color = np.array([0.055, 0.072, 0.105])
    opt.point_size = 2.6

    vis.add_geometry(pcd)
    if len(bboxes.lines) > 0:
        vis.add_geometry(bboxes)

    def set_mode(mode_key: str):
        def _cb(v):
            state["mode"] = mode_key
            pcd.colors = o3d.utility.Vector3dVector(cols[mode_key])
            v.update_geometry(pcd)
            return False
        return _cb

    def toggle_boxes(v):
        if len(bboxes.lines) == 0:
            return False
        if state["show_boxes"]:
            v.remove_geometry(bboxes, reset_bounding_box=False)
            state["show_boxes"] = False
        else:
            v.add_geometry(bboxes, reset_bounding_box=False)
            state["show_boxes"] = True
        return False

    vis.register_key_callback(ord("1"), set_mode("rgb"))
    vis.register_key_callback(ord("2"), set_mode("sem"))
    vis.register_key_callback(ord("3"), set_mode("pano"))
    vis.register_key_callback(ord("4"), set_mode("inst"))
    vis.register_key_callback(ord("B"), toggle_boxes)

    print("Interactive 3D Panoptic Viewer launched!")
    print("  Press [1]=RGB  [2]=Semantic  [3]=Panoptic  [4]=Instances  [B]=Toggle 3D BBoxes")
    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else r"D:\KITTI6Cam_Panoptic_0327"
    launch_viewer(target)
