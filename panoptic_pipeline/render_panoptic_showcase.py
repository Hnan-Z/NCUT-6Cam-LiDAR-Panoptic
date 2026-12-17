"""
Publication-grade SemanticKITTI / nuScenes-style 3D Panoptic Visualization Renderer.

Generates:
  - 03_kitti_panoptic_3d_overview.png:
      2x2 comparison with translucent yaw-oriented 3D OBBs, ground metric grid,
      collision-free callout badges, and SemanticKITTI BEV panoptic map.
  - 04_panoptic_3d_closeup_views.png:
      2x2 high-detail 3D perspectives with oriented 3D OBBs and glowing thing points.
  - 05_hero_paper_figure.png:
      CVPR/RA-L paper-grade Hero Teaser combining:
        [Top]    360-deg Seamless Stitched 6-Cam Panorama + Panoptic Masks + Projected LiDAR
        [Middle] 3-Panel 3D Global Point Cloud: 6-Cam RGB | 3D Semantic | 3D Panoptic + Oriented OBBs
        [Bottom] SemanticKITTI Metric BEV Map (Oriented OBBs + 6-Cam Fan) + 2 Close-Up Zoom Insets
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from calib_utils import imread_unicode, imwrite_unicode
from panoptic_ontology import SEMANTIC_CLASSES


BG_DARK = (22, 16, 11)  # Deep SemanticKITTI midnight navy (BGR)


def _look_at(eye: np.ndarray, center: np.ndarray, up: np.ndarray) -> np.ndarray:
    fwd = center - eye
    fwd = fwd / (np.linalg.norm(fwd) + 1e-9)
    right = np.cross(fwd, up)
    right = right / (np.linalg.norm(right) + 1e-9)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])
    t = -R @ eye
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _get_box_corners(inst: dict) -> np.ndarray:
    if "obb_corners" in inst and len(inst["obb_corners"]) == 8:
        return np.array(inst["obb_corners"], dtype=np.float64)
    x0, y0, z0 = inst["min_bound"]
    x1, y1, z1 = inst["max_bound"]
    return np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float64,
    )


def _draw_ground_grid_3d(
    canvas: np.ndarray,
    T: np.ndarray,
    f: float,
    cx: float,
    cy: float,
    z_ground: float,
    grid_extent: float = 20.0,
    grid_step: float = 2.0,
) -> None:
    """Draw subtle 3D architectural metric ground grid + range rings on z = z_ground."""
    H, W = canvas.shape[:2]

    def proj_pt(p3: np.ndarray) -> Optional[Tuple[int, int]]:
        cc = T[:3, :3] @ p3 + T[:3, 3]
        if cc[2] <= 0.35:
            return None
        return (int(round(f * cc[0] / cc[2] + cx)), int(round(f * cc[1] / cc[2] + cy)))

    grid_col = (38, 30, 23)
    # Straight metric grid lines
    coords = np.arange(-grid_extent, grid_extent + 0.01, grid_step)
    for v in coords:
        for seg_a, seg_b in [
            (np.array([v, -grid_extent, z_ground]), np.array([v, grid_extent, z_ground])),
            (np.array([-grid_extent, v, z_ground]), np.array([grid_extent, v, z_ground])),
        ]:
            # Sample sub-segments so lines never clip badly behind camera
            pts2 = []
            for s in np.linspace(0.0, 1.0, 18):
                p = proj_pt(seg_a * (1.0 - s) + seg_b * s)
                if p is not None and -W < p[0] < 2 * W and -H < p[1] < 2 * H:
                    pts2.append(p)
                else:
                    if len(pts2) >= 2:
                        cv2.polylines(canvas, [np.array(pts2, np.int32)], False, grid_col, 1, cv2.LINE_AA)
                    pts2 = []
            if len(pts2) >= 2:
                cv2.polylines(canvas, [np.array(pts2, np.int32)], False, grid_col, 1, cv2.LINE_AA)

    # Subtle concentric metric rings on the road plane around the sensor rig
    ring_step = 5.0 if grid_extent >= 12.0 else 2.0
    for rm in np.arange(ring_step, grid_extent + 0.01, ring_step):
        ang = np.linspace(0, 2 * np.pi, 96)
        pts2 = []
        for a in ang:
            p = proj_pt(np.array([rm * np.cos(a), rm * np.sin(a), z_ground]))
            if p is not None and -W < p[0] < 2 * W and -H < p[1] < 2 * H:
                pts2.append(p)
            else:
                if len(pts2) >= 2:
                    cv2.polylines(canvas, [np.array(pts2, np.int32)], False, (52, 42, 32), 1, cv2.LINE_AA)
                pts2 = []
        if len(pts2) >= 2:
            cv2.polylines(canvas, [np.array(pts2, np.int32)], False, (52, 42, 32), 1, cv2.LINE_AA)

    # Origin sensor rig glowing marker
    p0 = proj_pt(np.array([0.0, 0.0, z_ground + 0.05]))
    if p0 is not None and 0 <= p0[0] < W and 0 <= p0[1] < H:
        cv2.circle(canvas, p0, 7, (255, 225, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, p0, 12, (255, 255, 255), 1, cv2.LINE_AA)


def _place_non_overlapping_labels(
    canvas: np.ndarray,
    label_requests: List[Tuple[int, int, str, Tuple[int, int, int]]],
    font_scale: float = 0.43,
) -> None:
    """Place callout badges cleanly without overlap, using short leader lines when nudged."""
    H, W = canvas.shape[:2]
    placed: List[Tuple[int, int, int, int]] = []

    for ax, ay, text, bcol in label_requests:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        bw, bh = tw + 10, th + 8
        bx = int(np.clip(ax - bw // 2, 6, W - bw - 6))
        by = int(np.clip(ay - bh - 4, 6, H - bh - 6))

        # Search small candidate offsets to eliminate collisions
        best_pos = None
        for dy in (0, -bh - 4, bh + 6, -2 * bh - 8, 2 * bh + 12):
            for dx in (0, -bw // 2, bw // 2, -bw, bw):
                cx0 = int(np.clip(bx + dx, 6, W - bw - 6))
                cy0 = int(np.clip(by + dy, 6, H - bh - 6))
                cx1, cy1 = cx0 + bw, cy0 + bh
                clash = False
                for px0, py0, px1, py1 in placed:
                    if not (cx1 + 3 < px0 or cx0 - 3 > px1 or cy1 + 3 < py0 or cy0 - 3 > py1):
                        clash = True
                        break
                if not clash:
                    best_pos = (cx0, cy0, cx1, cy1)
                    break
            if best_pos is not None:
                break

        if best_pos is None:
            continue
        x0, y0, x1, y1 = best_pos
        placed.append(best_pos)

        # Leader line if shifted from anchor
        lx, ly = (x0 + x1) // 2, y1 if y1 < ay else y0
        if abs(lx - ax) + abs(ly - ay) > 8:
            cv2.line(canvas, (ax, ay), (lx, ly), bcol, 1, cv2.LINE_AA)
            cv2.circle(canvas, (ax, ay), 3, bcol, -1, cv2.LINE_AA)

        cv2.rectangle(canvas, (x0, y0), (x1, y1), (20, 15, 11), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), bcol, 1, cv2.LINE_AA)
        cv2.putText(canvas, text, (x0 + 5, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale, bcol, 1, cv2.LINE_AA)


def render_pointcloud_perspective(
    xyz: np.ndarray,
    rgb_u8: np.ndarray,
    eye: List[float],
    center: List[float],
    up: List[float] = (0.0, 0.0, 1.0),
    width: int = 1200,
    height: int = 760,
    fov_deg: float = 56.0,
    point_radius: int = 2,
    inst_ids: Optional[np.ndarray] = None,
    instances_meta: Optional[List[dict]] = None,
    draw_bboxes: bool = False,
    draw_tags: bool = False,
    draw_grid: bool = True,
    z_ground: Optional[float] = None,
    grid_extent: float = 18.0,
    z_clip_max: Optional[float] = None,
) -> np.ndarray:
    """
    Publication-grade 3D point cloud + translucent oriented 3D OBB renderer.
    """
    keep = np.ones(len(xyz), dtype=bool)
    if z_clip_max is not None:
        keep &= xyz[:, 2] <= z_clip_max
    xyz_k = xyz[keep]
    rgb_k = rgb_u8[keep]
    inst_k = inst_ids[keep] if inst_ids is not None else np.zeros(len(xyz_k), dtype=np.int32)

    T = _look_at(np.asarray(eye, float), np.asarray(center, float), np.asarray(up, float))
    f = (0.5 * width) / np.tan(np.deg2rad(fov_deg * 0.5))
    cx, cy = width * 0.5, height * 0.5

    canvas = np.full((height, width, 3), BG_DARK, dtype=np.uint8)
    if draw_grid:
        zg = float(np.percentile(xyz[:, 2], 4)) if z_ground is None else z_ground
        _draw_ground_grid_3d(
            canvas, T, f, cx, cy, zg,
            grid_extent=grid_extent, grid_step=2.5 if grid_extent >= 12.0 else 1.0,
        )

    pc = xyz_k @ T[:3, :3].T + T[:3, 3]
    z = pc[:, 2]
    m = (z > 0.25) & (z < 48.0)
    pc, z, col, iid = pc[m], z[m], rgb_k[m], inst_k[m]

    pad_r = point_radius + 1
    u = np.round(f * pc[:, 0] / z + cx).astype(np.int32)
    v = np.round(f * pc[:, 1] / z + cy).astype(np.int32)
    in_b = (u >= pad_r) & (u < width - pad_r) & (v >= pad_r) & (v < height - pad_r)
    u, v, z, col, iid = u[in_b], v[in_b], z[in_b], col[in_b], iid[in_b]

    # Subtle atmospheric depth shading for realistic 3D depth perception
    z_max_sh = float(np.percentile(z, 95)) if len(z) > 0 else 20.0
    shade = np.clip(1.08 - 0.30 * (z / max(z_max_sh, 5.0)), 0.72, 1.08)[:, None]
    bgr = np.clip(col[:, ::-1].astype(np.float32) * shade, 0, 255).astype(np.uint8)

    # Sort back-to-front
    order = np.argsort(z)[::-1]
    u, v, z, bgr, iid = u[order], v[order], z[order], bgr[order], iid[order]

    # Splat stuff with crisp standard disk, thing instances with slightly bolder vivid disk!
    def splat(uu, vv, bb, rad):
        if len(uu) == 0:
            return
        for dy in range(-rad, rad + 1):
            for dx in range(-rad, rad + 1):
                if dx * dx + dy * dy <= rad * rad + 0.45:
                    canvas[vv + dy, uu + dx] = bb

    is_th = iid > 0
    splat(u[~is_th], v[~is_th], bgr[~is_th], point_radius)
    splat(u[is_th], v[is_th], bgr[is_th], point_radius + 1)

    # Draw translucent shaded yaw-oriented 3D OBBs + crisp edges + collision-free tags
    if draw_bboxes and instances_meta:
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        faces = [
            (0, 1, 2, 3), (4, 5, 6, 7),
            (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
        ]
        box_items = []
        for inst in instances_meta:
            c3 = np.array(inst["center"], dtype=np.float64)
            if z_clip_max is not None and inst["min_bound"][2] > z_clip_max:
                continue
            cc = T[:3, :3] @ c3 + T[:3, 3]
            if cc[2] <= 0.45:
                continue
            box_items.append((float(cc[2]), inst))
        box_items.sort(key=lambda x: x[0], reverse=True)

        # Translucent face layer (single alpha blend for super crisp look)
        face_layer = canvas.copy()
        label_reqs: List[Tuple[int, int, str, Tuple[int, int, int]]] = []

        for _, inst in box_items:
            corners = _get_box_corners(inst)
            cc = corners @ T[:3, :3].T + T[:3, 3]
            if np.any(cc[:, 2] <= 0.25):
                continue
            bu = np.round(f * cc[:, 0] / cc[:, 2] + cx).astype(np.int32)
            bv = np.round(f * cc[:, 1] / cc[:, 2] + cy).astype(np.int32)
            pts2 = np.column_stack([bu, bv])
            r, g, b = inst["rgb"]
            bcol = (int(b), int(g), int(r))
            for f_idx in faces:
                poly = pts2[list(f_idx)]
                cv2.fillConvexPoly(face_layer, poly, bcol)

        cv2.addWeighted(face_layer, 0.14, canvas, 0.86, 0, dst=canvas)

        for _, inst in box_items:
            corners = _get_box_corners(inst)
            cc = corners @ T[:3, :3].T + T[:3, 3]
            if np.any(cc[:, 2] <= 0.25):
                continue
            bu = np.round(f * cc[:, 0] / cc[:, 2] + cx).astype(np.int32)
            bv = np.round(f * cc[:, 1] / cc[:, 2] + cy).astype(np.int32)
            r, g, b = inst["rgb"]
            bcol = (int(b), int(g), int(r))
            for a, b_idx in edges:
                cv2.line(canvas, (int(bu[a]), int(bv[a])), (int(bu[b_idx]), int(bv[b_idx])), bcol, 2, cv2.LINE_AA)

            if draw_tags:
                top_c = corners[4:8].mean(axis=0) + np.array([0.0, 0.0, 0.12])
                tc = T[:3, :3] @ top_c + T[:3, 3]
                if tc[2] > 0.45:
                    tx = int(round(f * tc[0] / tc[2] + cx))
                    ty = int(round(f * tc[1] / tc[2] + cy))
                    if 24 <= tx < width - 24 and 24 <= ty < height - 24:
                        star = "*" if inst.get("cross_camera_fused") else ""
                        tag = f"#{inst['instance_id']} {inst['class_name']}{star}"
                        label_reqs.append((tx, ty, tag, bcol))

        if draw_tags and label_reqs:
            # Prioritize near / cross-camera fused instances when resolving label overlaps
            label_reqs.reverse()
            _place_non_overlapping_labels(canvas, label_reqs, font_scale=0.41)

    return canvas


def render_kitti_bev_panoptic(
    xyz: np.ndarray,
    pano_rgb: np.ndarray,
    inst_ids: np.ndarray,
    instances_meta: List[dict],
    cams_json_path: Optional[Path] = None,
    width: int = 1200,
    height: int = 760,
    range_m: float = 16.0,
    z_clip_max: float = 10.0,
) -> np.ndarray:
    """Render a crisp metric SemanticKITTI-style BEV panoptic map with rotated OBBs & 6-cam fan."""
    canvas = np.full((height, width, 3), BG_DARK, dtype=np.uint8)
    cx, cy = width // 2, height // 2
    ppm = min(width, height) / (2.0 * range_m)

    # Subtle 6-camera alternating sector wedges
    if cams_json_path and cams_json_path.exists():
        cdata = json.loads(cams_json_path.read_text(encoding="utf-8"))
        cams_sorted = sorted(cdata["cameras"].items(), key=lambda kv: kv[1]["slot_id"])
        fan = canvas.copy()
        for idx, (_, cinfo) in enumerate(cams_sorted):
            az = cinfo["azimuth_deg"]
            if idx % 2 == 0:
                rad_px = int(round(range_m * 0.96 * ppm))
                cv2.ellipse(fan, (cx, cy), (rad_px, rad_px), 0, -az - 30, -az + 30, (36, 28, 20), -1)
        cv2.addWeighted(fan, 0.45, canvas, 0.55, 0, dst=canvas)

    # Metric concentric range rings
    step = 5 if range_m > 10.0 else 1
    for rm in range(step, int(range_m) + 1, step):
        rad = int(round(rm * ppm))
        cv2.circle(canvas, (cx, cy), rad, (60, 48, 36), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{rm}m", (cx + rad + 5, cy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (165, 155, 140), 1, cv2.LINE_AA)

    cv2.line(canvas, (0, cy), (width, cy), (40, 32, 24), 1)
    cv2.line(canvas, (cx, 0), (cx, height), (40, 32, 24), 1)

    if cams_json_path and cams_json_path.exists():
        cdata = json.loads(cams_json_path.read_text(encoding="utf-8"))
        for _, cinfo in cdata["cameras"].items():
            az = np.deg2rad(cinfo["azimuth_deg"])
            ex = int(round(cx + np.cos(az) * range_m * 0.94 * ppm))
            ey = int(round(cy - np.sin(az) * range_m * 0.94 * ppm))
            cv2.line(canvas, (cx, cy), (ex, ey), (68, 56, 44), 1, cv2.LINE_AA)
            lx = int(round(cx + np.cos(az) * (range_m * 0.87) * ppm))
            ly = int(round(cy - np.sin(az) * (range_m * 0.87) * ppm))
            cv2.putText(canvas, f"C{cinfo['slot_id']}", (lx - 12, ly + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 210, 80), 1, cv2.LINE_AA)

    # Plot stuff points then vivid thing instance points
    keep = xyz[:, 2] <= z_clip_max
    pts, cols, iids = xyz[keep], pano_rgb[keep], inst_ids[keep]
    px = np.round(cx + pts[:, 0] * ppm).astype(np.int32)
    py = np.round(cy - pts[:, 1] * ppm).astype(np.int32)
    in_b = (px >= 3) & (px < width - 3) & (py >= 3) & (py < height - 3)
    px, py, cols, iids, pz = px[in_b], py[in_b], cols[in_b], iids[in_b], pts[in_b, 2]

    st = iids == 0
    if np.any(st):
        ord_s = np.argsort(pz[st])
        sx, sy, sc = px[st][ord_s], py[st][ord_s], cols[st][ord_s][:, ::-1]
        canvas[sy, sx] = sc

    th = iids > 0
    if np.any(th):
        ord_t = np.argsort(pz[th])
        tx, ty, tc = px[th][ord_t], py[th][ord_t], cols[th][ord_t][:, ::-1]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                canvas[ty + dy, tx + dx] = tc

    # Draw translucent rotated OBB footprints + heading ticks + non-overlapping labels!
    fill_ov = canvas.copy()
    label_reqs: List[Tuple[int, int, str, Tuple[int, int, int]]] = []
    for inst in instances_meta:
        corners = _get_box_corners(inst)[:4, :2]
        poly = np.column_stack([
            np.round(cx + corners[:, 0] * ppm).astype(np.int32),
            np.round(cy - corners[:, 1] * ppm).astype(np.int32),
        ])
        r, g, b = inst["rgb"]
        bcol = (int(b), int(g), int(r))
        cv2.fillConvexPoly(fill_ov, poly, bcol)

    cv2.addWeighted(fill_ov, 0.22, canvas, 0.78, 0, dst=canvas)

    for inst in instances_meta:
        corners = _get_box_corners(inst)[:4, :2]
        poly = np.column_stack([
            np.round(cx + corners[:, 0] * ppm).astype(np.int32),
            np.round(cy - corners[:, 1] * ppm).astype(np.int32),
        ])
        r, g, b = inst["rgb"]
        bcol = (int(b), int(g), int(r))
        cv2.polylines(canvas, [poly], True, bcol, 2, cv2.LINE_AA)

        # Heading indicator from center to front edge midpoint (corners 1-2)
        c_xy = poly.mean(axis=0).astype(np.int32)
        f_xy = ((poly[1] + poly[2]) * 0.5).astype(np.int32)
        cv2.line(canvas, tuple(c_xy), tuple(f_xy), (255, 255, 255), 1, cv2.LINE_AA)

        ax, ay = int(c_xy[0]), int(poly[:, 1].min())
        if 12 <= ax < width - 12 and 12 <= ay < height - 12:
            star = "*" if inst.get("cross_camera_fused") else ""
            tag = f"#{inst['instance_id']} {inst['class_name'][:6]}{star}"
            label_reqs.append((ax, ay, tag, bcol))

    _place_non_overlapping_labels(canvas, label_reqs, font_scale=0.39)

    # Sensor rig marker at origin
    cv2.circle(canvas, (cx, cy), 8, (255, 228, 0), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 13, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "6-Cam+LiDAR", (cx + 15, cy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 246, 255), 1, cv2.LINE_AA)
    return canvas


def compose_2x2_panel(
    panels: List[np.ndarray],
    titles: List[str],
    footer_legend: Optional[List[Tuple[str, Tuple[int, int, int]]]] = None,
    banner_title: str = "",
) -> np.ndarray:
    h, w = panels[0].shape[:2]
    pad = 14
    bar_h = 44
    top_h = 60 if banner_title else 0
    leg_h = 62 if footer_legend else 0
    cw = 2 * w + 3 * pad
    ch = top_h + 2 * (h + bar_h) + 3 * pad + leg_h
    canvas = np.full((ch, cw, 3), (16, 12, 8), dtype=np.uint8)

    if banner_title:
        cv2.rectangle(canvas, (0, 0), (cw, top_h), (32, 23, 16), -1)
        cv2.putText(canvas, banner_title, (22, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (245, 242, 238), 2, cv2.LINE_AA)

    for idx, (img, tit) in enumerate(zip(panels, titles)):
        r, c = divmod(idx, 2)
        x0 = pad + c * (w + pad)
        y0 = top_h + pad + r * (h + bar_h + pad) + bar_h
        cv2.rectangle(canvas, (x0, y0 - bar_h), (x0 + w, y0), (38, 28, 20), -1)
        cv2.putText(canvas, tit, (x0 + 14, y0 - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (245, 240, 232), 2, cv2.LINE_AA)
        canvas[y0 : y0 + h, x0 : x0 + w] = img
        cv2.rectangle(canvas, (x0, y0 - bar_h), (x0 + w, y0 + h), (78, 60, 46), 1)

    if footer_legend:
        ly = ch - leg_h + 10
        cv2.rectangle(canvas, (pad, ly - 4), (cw - pad, ch - 8), (30, 22, 16), -1)
        x_cur = pad + 18
        cv2.putText(canvas, "Legend:", (x_cur, ly + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (220, 228, 240), 2, cv2.LINE_AA)
        x_cur += 92
        for name, rgb in footer_legend:
            bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
            cv2.rectangle(canvas, (x_cur, ly + 10), (x_cur + 22, ly + 32), bgr, -1)
            cv2.rectangle(canvas, (x_cur, ly + 10), (x_cur + 22, ly + 32), (225, 230, 238), 1)
            cv2.putText(canvas, name, (x_cur + 28, ly + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (235, 240, 248), 1, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 1)
            x_cur += tw + 50
            if x_cur > cw - 180:
                break

    return canvas


def compose_hero_paper_figure(
    pano_img: Optional[np.ndarray],
    p_rgb: np.ndarray,
    p_sem: np.ndarray,
    p_pano: np.ndarray,
    p_bev: np.ndarray,
    p_zoom1: np.ndarray,
    p_zoom2: np.ndarray,
    legend: List[Tuple[str, Tuple[int, int, int]]],
    banner: str,
    zoom_titles: Tuple[str, str],
) -> np.ndarray:
    """
    Assemble a CVPR / RA-L Paper Teaser Hero Figure (2880 x ~2020):
      - Banner
      - Full-width 360-deg Seamless 6-Cam Panoptic + LiDAR Panorama
      - 3-column 3D comparison: RGB | Semantic | Panoptic + Oriented 3D OBBs
      - 2-column bottom: Metric BEV Panoptic Map (left 56%) | 2 stacked Close-Up 3D Zooms (right 44%)
      - Bottom Legend Bar
    """
    W_tot = 2880
    pad = 14
    bar_h = 38
    top_h = 58
    leg_h = 58

    # Top panorama panel
    pano_w_t = W_tot - 2 * pad
    pano_h_t = 460
    if pano_img is not None:
        pano_rs = cv2.resize(pano_img, (pano_w_t, pano_h_t), interpolation=cv2.INTER_AREA)
    else:
        pano_rs = np.full((pano_h_t, pano_w_t, 3), BG_DARK, dtype=np.uint8)

    # Middle 3 columns
    mid_w = (W_tot - 4 * pad) // 3
    mid_h = 580
    m1 = cv2.resize(p_rgb, (mid_w, mid_h), interpolation=cv2.INTER_AREA)
    m2 = cv2.resize(p_sem, (mid_w, mid_h), interpolation=cv2.INTER_AREA)
    m3 = cv2.resize(p_pano, (mid_w, mid_h), interpolation=cv2.INTER_AREA)

    # Bottom row: BEV on left + 2 side-by-side close-up zooms on right
    bot_h = 640
    bev_w = 1320
    zoom_w = (W_tot - 4 * pad - bev_w) // 2
    b_bev = cv2.resize(p_bev, (bev_w, bot_h), interpolation=cv2.INTER_AREA)
    b_z1 = cv2.resize(p_zoom1, (zoom_w, bot_h), interpolation=cv2.INTER_AREA)
    b_z2 = cv2.resize(p_zoom2, (zoom_w, bot_h), interpolation=cv2.INTER_AREA)

    H_tot = top_h + (bar_h + pano_h_t) + (bar_h + mid_h) + (bar_h + bot_h) + 4 * pad + leg_h
    canvas = np.full((H_tot, W_tot, 3), (15, 11, 8), dtype=np.uint8)

    # Banner
    cv2.rectangle(canvas, (0, 0), (W_tot, top_h), (34, 24, 16), -1)
    cv2.putText(canvas, banner, (22, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.86, (248, 245, 240), 2, cv2.LINE_AA)

    def place_box(x, y, img, title):
        ih, iw = img.shape[:2]
        cv2.rectangle(canvas, (x, y), (x + iw, y + bar_h), (40, 29, 21), -1)
        cv2.putText(canvas, title, (x + 12, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 240, 232), 2, cv2.LINE_AA)
        canvas[y + bar_h : y + bar_h + ih, x : x + iw] = img
        cv2.rectangle(canvas, (x, y), (x + iw, y + bar_h + ih), (82, 64, 48), 1)

    y_cur = top_h + pad
    place_box(pad, y_cur, pano_rs, "A. Seamless 360-deg 6-Camera Stitched Panorama  +  Synchronized YOLOv11-seg Global Panoptic Masks  +  Projected 3D LiDAR Points")

    y_cur += bar_h + pano_h_t + pad
    place_box(pad, y_cur, m1, "B1. Global 360-deg Point Cloud (6-Cam RGB Textured)")
    place_box(2 * pad + mid_w, y_cur, m2, "B2. 3D Semantic Segmentation (Stuff + Things)")
    place_box(3 * pad + 2 * mid_w, y_cur, m3, "B3. 3D Panoptic Segmentation (Unique Instances + Oriented 3D OBBs)")

    y_cur += bar_h + mid_h + pad
    place_box(pad, y_cur, b_bev, "C1. SemanticKITTI-Style Metric BEV Panoptic Map (Oriented 3D Footprints, 6-Cam FOV Fan, * = Cross-Cam Fused)")
    place_box(2 * pad + bev_w, y_cur, b_z1, zoom_titles[0])
    place_box(3 * pad + bev_w + zoom_w, y_cur, b_z2, zoom_titles[1])

    # Footer legend
    ly = H_tot - leg_h + 8
    cv2.rectangle(canvas, (pad, ly - 4), (W_tot - pad, H_tot - 8), (30, 22, 16), -1)
    x_cur = pad + 18
    cv2.putText(canvas, "SemanticKITTI-6Cam Panoptic Ontology:", (x_cur, ly + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 228, 240), 2, cv2.LINE_AA)
    x_cur += 410
    for name, rgb in legend:
        bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
        cv2.rectangle(canvas, (x_cur, ly + 9), (x_cur + 22, ly + 31), bgr, -1)
        cv2.rectangle(canvas, (x_cur, ly + 9), (x_cur + 22, ly + 31), (225, 230, 238), 1)
        cv2.putText(canvas, name, (x_cur + 28, ly + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (238, 242, 248), 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 1)
        x_cur += tw + 52
    return canvas


def render_all_showcase_figures(output_dir: str | Path) -> Dict[str, str]:
    output_dir = Path(output_dir)
    seq_dir = output_dir / "sequences" / "00"
    ply_dir = seq_dir / "panoptic_ply"
    vis_dir = output_dir / "showcase"
    vis_dir.mkdir(parents=True, exist_ok=True)

    cache = np.load(str(ply_dir / "global_360_cache.npz"))
    xyz = cache["xyz"].astype(np.float64)
    rgb = cache["rgb"]
    sem = cache["sem"]
    inst = cache["inst"]
    sem_rgb = cache["sem_rgb"]
    pano_rgb = cache["pano_rgb"]
    instances_meta = json.loads((ply_dir / "global_360_instances.json").read_text(encoding="utf-8"))

    n_inst = len(instances_meta)
    n_fused = sum(1 for x in instances_meta if x.get("cross_camera_fused"))

    r_xy = np.linalg.norm(xyz[:, :2], axis=1)
    r_p90 = float(np.percentile(r_xy, 90))
    is_outdoor = r_p90 > 6.5
    z_ground = float(np.percentile(xyz[:, 2], 4))

    if is_outdoor:
        r_view = float(np.clip(np.percentile(r_xy, 95), 11.5, 19.0))
        eye_3d = [-r_view * 0.72, -r_view * 0.68, r_view * 0.74]
        ctr_3d = [0.0, 0.2, -0.35]
        z_clip = None
        bev_range = float(np.clip(np.percentile(r_xy, 96), 12.0, 19.0))
        grid_ext = bev_range
    else:
        eye_3d = [-4.6, -4.6, 5.8]
        ctr_3d = [0.2, 0.2, -0.55]
        z_clip = 0.52
        bev_range = 5.6
        grid_ext = 5.0

    p1 = render_pointcloud_perspective(
        xyz, rgb, eye_3d, ctr_3d, fov_deg=54, point_radius=2, inst_ids=inst,
        draw_grid=True, z_ground=z_ground, grid_extent=grid_ext, z_clip_max=z_clip,
    )
    p2 = render_pointcloud_perspective(
        xyz, sem_rgb, eye_3d, ctr_3d, fov_deg=54, point_radius=2, inst_ids=inst,
        draw_grid=True, z_ground=z_ground, grid_extent=grid_ext, z_clip_max=z_clip,
    )
    p3 = render_pointcloud_perspective(
        xyz, pano_rgb, eye_3d, ctr_3d, fov_deg=54, point_radius=2, inst_ids=inst,
        instances_meta=instances_meta, draw_bboxes=True, draw_tags=True,
        draw_grid=True, z_ground=z_ground, grid_extent=grid_ext, z_clip_max=z_clip,
    )
    p4 = render_kitti_bev_panoptic(
        xyz, pano_rgb, inst, instances_meta,
        cams_json_path=seq_dir / "calib_6cam.json", range_m=bev_range,
        z_clip_max=10.0 if is_outdoor else 0.52,
    )

    present_sems = sorted(set(int(s) for s in np.unique(sem) if s in SEMANTIC_CLASSES and s != 0))
    legend = [(SEMANTIC_CLASSES[s]["name"], SEMANTIC_CLASSES[s]["rgb"]) for s in present_sems]

    banner = (
        f"6-Camera + Velodyne HDL-32E Global 3D Panoptic Segmentation (SemanticKITTI Format)  |  "
        f"{len(xyz):,} pts  |  {n_inst} Global 3D Instances ({n_fused} Cross-Cam Fused)"
    )
    fig3 = compose_2x2_panel(
        [p1, p2, p3, p4],
        [
            "1. Global 360-deg Point Cloud (6-Cam RGB Mapped)",
            "2. 3D Semantic Segmentation (Stuff + Things)",
            f"3. 3D Panoptic Segmentation ({n_inst} Instances + Oriented 3D OBBs)",
            "4. KITTI-Style Metric BEV Panoptic Map (Oriented Footprints, * = Cross-Cam Fused)",
        ],
        footer_legend=legend,
        banner_title=banner,
    )
    out3 = vis_dir / "03_kitti_panoptic_3d_overview.png"
    imwrite_unicode(out3, fig3)

    # Pick the two richest/largest cross-camera fused instances to frame automatic close-up zooms!
    fused_sorted = sorted(
        [x for x in instances_meta if x.get("cross_camera_fused")] or instances_meta,
        key=lambda x: x["num_points"],
        reverse=True,
    )

    if is_outdoor:
        # Auto-aim 2 Hero zoom-ins at the two richest cross-camera fused zones + 4 quadrant closeups
        def make_zoom(target_inst: dict, fallback_ctr: List[float]) -> np.ndarray:
            c = np.array(target_inst["center"] if target_inst else fallback_ctr, dtype=np.float64)
            v_dir = c[:2] / (np.linalg.norm(c[:2]) + 1e-6)
            # Place virtual camera behind/above origin looking directly at the hero cluster
            eye_z = np.array([-v_dir[0] * 2.2 - v_dir[1] * 2.0, -v_dir[1] * 2.2 + v_dir[0] * 2.0, 2.8])
            return render_pointcloud_perspective(
                xyz, pano_rgb, eye_z.tolist(), [float(c[0]), float(c[1]), float(c[2])],
                width=900, height=760, fov_deg=54, point_radius=3, inst_ids=inst,
                instances_meta=instances_meta, draw_bboxes=True, draw_tags=True,
                draw_grid=True, z_ground=z_ground, grid_extent=grid_ext,
            )

        t1 = fused_sorted[0] if len(fused_sorted) > 0 else None
        # Pick second target at least 45 deg away in azimuth from first
        t2 = None
        if t1 is not None:
            az1 = np.arctan2(t1["center"][1], t1["center"][0])
            for cand in fused_sorted[1:]:
                az2 = np.arctan2(cand["center"][1], cand["center"][0])
                diff = abs((az2 - az1 + np.pi) % (2 * np.pi) - np.pi)
                if diff > np.deg2rad(55):
                    t2 = cand
                    break
        if t2 is None and len(fused_sorted) > 1:
            t2 = fused_sorted[1]

        z1_img = make_zoom(t1, [5.0, 3.0, -0.4])
        z2_img = make_zoom(t2, [-5.0, -3.0, -0.4])
        z1_tit = (
            f"C2. Close-Up 3D Panoptic: #{t1['instance_id']} {t1['class_name']} ({'+'.join(t1['cameras'])})"
            if t1 else "C2. Close-Up 3D Panoptic View A"
        )
        z2_tit = (
            f"C3. Close-Up 3D Panoptic: #{t2['instance_id']} {t2['class_name']} ({'+'.join(t2['cameras'])})"
            if t2 else "C3. Close-Up 3D Panoptic View B"
        )

        views = [
            ([-2.5, -2.5, 3.4], [6.0, 4.0, -0.4], "A. Outdoor Panoptic 3D Perspective (+X/+Y Sector)"),
            ([2.5, -2.5, 3.4], [-6.0, 4.0, -0.4], "B. Outdoor Panoptic 3D Perspective (-X/+Y Sector)"),
            ([2.5, 2.5, 3.4], [-6.0, -4.0, -0.4], "C. Outdoor Panoptic 3D Perspective (-X/-Y Sector)"),
            ([-2.5, 2.5, 3.4], [6.0, -4.0, -0.4], "D. Outdoor Panoptic 3D Perspective (+X/-Y Sector)"),
        ]
        z_clip_c = None
    else:
        views = [
            ([-0.6, 0.3, 0.35], [3.2, -1.6, -0.35], "A. Panoptic 3D View - Monitors, Cabinet & People (+X/-Y)"),
            ([0.4, -0.6, 0.45], [-2.8, 2.2, -0.35], "B. Panoptic 3D View - Workstations, Chairs & People (-X/+Y)"),
            ([-0.4, -0.5, 0.40], [2.4, 2.8, -0.35], "C. Panoptic 3D View - Desks, Plants, Laptops & People (+X/+Y)"),
            ([0.6, 0.6, 0.35], [-2.6, -2.4, -0.35], "D. Panoptic 3D View - Whiteboard, Doorway & People (-X/-Y)"),
        ]
        z_clip_c = 0.95
        z1_img = render_pointcloud_perspective(
            xyz, pano_rgb, views[0][0], views[0][1], width=900, height=760, fov_deg=64, point_radius=2,
            inst_ids=inst, instances_meta=instances_meta, draw_bboxes=True, draw_tags=True, z_clip_max=0.95,
        )
        z2_img = render_pointcloud_perspective(
            xyz, pano_rgb, views[1][0], views[1][1], width=900, height=760, fov_deg=64, point_radius=2,
            inst_ids=inst, instances_meta=instances_meta, draw_bboxes=True, draw_tags=True, z_clip_max=0.95,
        )
        z1_tit, z2_tit = "C2. Interior Close-Up A", "C3. Interior Close-Up B"

    closeups = []
    for eye_v, ctr_v, _ in views:
        img_v = render_pointcloud_perspective(
            xyz, pano_rgb, eye_v, ctr_v, fov_deg=60, point_radius=3 if is_outdoor else 2,
            inst_ids=inst, instances_meta=instances_meta, draw_bboxes=True, draw_tags=True,
            draw_grid=True, z_ground=z_ground, grid_extent=grid_ext, z_clip_max=z_clip_c,
        )
        closeups.append(img_v)

    fig4 = compose_2x2_panel(
        closeups,
        [v[2] for v in views],
        footer_legend=legend,
        banner_title="3D Panoptic Close-Up Perspectives (Occlusion-Aware Lifting + 3D DBSCAN + Oriented 3D OBBs)",
    )
    out4 = vis_dir / "04_panoptic_3d_closeup_views.png"
    imwrite_unicode(out4, fig4)

    # Assemble Hero CVPR/RA-L Teaser Figure (05_hero_paper_figure.png)
    pano_p = vis_dir / "00_360_panorama_panoptic.jpg"
    pano_img = imread_unicode(pano_p) if pano_p.exists() else None
    fig5 = compose_hero_paper_figure(
        pano_img, p1, p2, p3, p4, z1_img, z2_img, legend, banner, (z1_tit, z2_tit)
    )
    out5 = vis_dir / "05_hero_paper_figure.png"
    imwrite_unicode(out5, fig5)

    return {
        "panorama_360": str(pano_p),
        "overview_3d": str(out3),
        "closeups_3d": str(out4),
        "hero_paper": str(out5),
    }


if __name__ == "__main__":
    import sys
    out_dir = sys.argv[1] if len(sys.argv) > 1 else r"D:\KITTI6Cam_Panoptic_Today_154618"
    res = render_all_showcase_figures(out_dir)
    print("Rendered showcase figures:", res)
