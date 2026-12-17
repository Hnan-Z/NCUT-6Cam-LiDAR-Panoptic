# 6-Camera + Velodyne HDL-32E Calibration

This directory stores the unified intrinsic and extrinsic calibration parameters for the **6× Hikrobot MV-CB060-10GC-S (3072×2048)** surround ring and **Velodyne HDL-32E** LiDAR.

## Files
- `calib_6cam_ros90.json`: Complete JSON calibration containing camera matrices `K`, radial/tangential distortion `dist`, and 4×4 LiDAR-to-camera rigid transforms `T_cam_lidar` in the **ROS REP-103 LiDAR frame** (`+X` forward, `+Y` left, `+Z` up).
- `calib.txt`: Official KITTI-style projection matrices `P0`–`P5`, `R0_rect`, and `Tr_velo_to_cam`.

## Camera Ring Order (`P0`–`P5`)

| Index | Serial Number | Nominal View | Resolution |
| :---: | :---: | :---: | :---: |
| `image_0` (`P0`) | `DA7130249` | Front (`0°`) | `3072 × 2048` |
| `image_1` (`P1`) | `DA7130251` | Front-Right (`-60°`) | `3072 × 2048` |
| `image_2` (`P2`) | `DA9168310` | Rear-Right (`-120°`) | `3072 × 2048` |
| `image_3` (`P3`) | `DA4781843` | Rear (`180°`) | `3072 × 2048` |
| `image_4` (`P4`) | `DA4781827` | Rear-Left (`+120°`) | `3072 × 2048` |
| `image_5` (`P5`) | `DA9168307` | Front-Left (`+60°`) | `3072 × 2048` |

## Coordinate Frame Note (`VeloView` vs `velodyne_decoder` / ROS)
`velodyne_decoder` decodes raw HDL-32E PCAP scans in the standard **ROS REP-103** convention (`+X` forward), whereas VeloView exports with `+Y` forward. The exact relation is a `+90.0°` Z-axis rotation:

```text
T_cam_ros = T_cam_veloview @ R_z(+90°)
```

`calib_6cam_ros90.json` already incorporates this exact transform and has been verified to sub-pixel alignment on vertical poles, curbs, and vehicles across all 6 cameras.
