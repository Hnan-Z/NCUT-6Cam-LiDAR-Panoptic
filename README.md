# NCUT-6Cam-LiDAR-Panoptic

A multimodal 360° **6-Camera + LiDAR + Lifting Platform** data acquisition workstation and **SemanticKITTI-compatible 3D Panoptic Segmentation** dataset & toolkit developed at **InteractiveLab, North China University of Technology (NCUT)**.

The platform integrates a **Velodyne HDL-32E LiDAR**, **6× Hikrobot MV-CB060-10GC-S (6MP GigE) surround cameras**, and a **XINJE PLC motorized lifting platform** to capture hardware-synchronized, frame-aligned outdoor traffic scenes, and automatically lift synchronous 6-camera YOLOv11-seg predictions into dense, ghost-free global 3D semantic + instance panoptic point clouds with aligned 3D oriented bounding boxes (OBBs).

---

## 1. Acquisition & Synchronization Platform (`acquisition/`)

We developed a dedicated Windows desktop acquisition workstation (`acquisition/app_gui.py`) supporting:
- **6-Camera + LiDAR Synchronized Capture**: IEEE 1588 PTP (`Master/Slave`) + LiDAR-triggered GigE Action Command (`lidar_action`) with automatic `GevSCPSPacketSize` / `GevSCPD` 1 Gbps bandwidth budgeting.
- **Zero-Dependency Velodyne HDL-32E PCAP Recording**: Direct UDP `2368`/`8308` capture to standard `libpcap v2.4`, real-time BEV preview, and live **32-ring laser health monitoring** (`active_rings / 32`) with cold-weather / lens-fog alerts.
- **Motorized Lift Height Telemetry (`Δh`)**: Real-time XINJE PLC serial polling (`COM7`) with motion-phase tagging (`lift_height.csv`).
- **Frame-Aligned Standardization**: Background multi-threaded AVI-to-JPG & PCAP-to-PLY export producing frame-to-frame synchronized `lidar/`, `CAM/`, `sync_pairs.csv`, and KITTI-format sequences (`build_kitti_dataset.py`).

<p align="center">
  <img src="images/acquisition_gui.png" width="900" alt="Multimodal 6-Cam + LiDAR + Lift Acquisition Workstation">
</p>
<p align="center"><b>Figure 1.</b> Multimodal 6-Camera + Velodyne HDL-32E + PLC Lift Data Acquisition Workstation (<code>acquisition/app_gui.py</code>).</p>

---

## 2. Dataset Overview & Statistics (`v0.1-preview`)

Two verified outdoor preview scenes are packaged in **SemanticKITTI + 3D Panoptic PLY** format and available in [**GitHub Releases (`v0.1-preview`)**](../../releases/tag/v0.1-preview):

| Scene | Acquisition Mode | Motion / Span | Output Points | 6-Cam RGB Coverage | Global 3D Instances | Primary Classes | Archive (`Releases`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scene 1 (`160320_LiftClean`)** | Vertical-Lift Sweep (Up + Down) | `92.93 cm` vertical stroke | `495,631` (`457,821` static real + `37,810` sealed road) | `94.01%` | `13` (`3` cross-cam fused) | `12 car`, `1 person`, `road`, `building`, `curb` | `KITTI6Cam_Panoptic_Today_160320_LiftClean.zip` (`62.9 MB`) |
| **Scene 2 (`154918_Corridor42m_V3`)** | Horizontal 10 Hz LiDAR SLAM | `42.02 m` path (`1,262` scans, `51` 6-cam keyframes) | `1,412,888` (`100%` real static, ghost-free) | `99.90%` | `38` (`19` top row + `19` bottom row) | `38 car`, `road`, `sidewalk_curb`, `building_wall` | `KITTI6Cam_Panoptic_Today_154918_Corridor42m_V3.zip` (`104.4 MB`) |
| **Total (`v0.1-preview`)** | **2 Outdoor Modalities** | **Vertical + 42m SLAM** | **`1,908,519` pts** | **`94.0%–99.9%`** | **`51` 3D Instances** | **Full Panoptic (Thing + Stuff)** | **2 Release Archives (`167.3 MB`)** |

> **Note (`v0.1-preview`):** This release serves as the initial reference benchmark and production toolkit for scaling up to a multi-scene campus & urban traffic benchmark (`v1.0`).

---

## 3. 3D Reconstruction & Panoptic Segmentation Results

### Scene 1: Vertical-Lift Intersection (`160320_LiftClean`)
- **Algorithms**: Bidirectional Up/Down-stroke dynamic ghost removal (`111,218` moving vehicle ghosts removed) + Polar Free-Space Ray-Cast road cavity completion (`37,810` pts) + multi-height 6-camera fusion + Pinhole-Perspective Scale Consistency + Must-Not-Link Cross-Camera 3D Instance Fusion.

<p align="center">
  <img src="images/scene1_lift_panorama.jpg" width="900" alt="Scene 1 360 Panorama Panoptic">
</p>
<p align="center"><b>Scene 1 (a).</b> Seamless 360° 6-camera stitched panorama with synchronous YOLOv11-seg global instance IDs.</p>

<p align="center">
  <img src="images/scene1_lift_projection.jpg" width="900" alt="Scene 1 6-Cam LiDAR Projection">
</p>
<p align="center"><b>Scene 1 (b).</b> Depth-colored Velodyne HDL-32E LiDAR projection across all 6 surround cameras.</p>

<p align="center">
  <img src="images/scene1_lift_hero.jpg" width="900" alt="Scene 1 Vertical-Lift 3D Panoptic Overview">
</p>
<p align="center"><b>Scene 1 (c).</b> Ghost-free vertical-lift 3D RGB, semantic, and instance panoptic point cloud with aligned 3D OBBs (13 instances, 3 cross-camera fused).</p>

---

### Scene 2: 42m Parking Corridor 10 Hz SLAM (`154918_Corridor42m_V3`)
- **Algorithms**: Scan-to-Local-Submap Point-to-Plane ICP (`251` sync keyframes, median fitness `0.97`) + SLERP fusion of `1,262` raw 10 Hz scans + Temporal-Span Persistence dynamic removal + 51-keyframe quality-weighted 6-camera RGB blending (`99.90%` coverage) + Single-Bay L-Shape 3D Vehicle OBB fitting (`38/38` verified 1-to-1 match: 19 top-row + 19 bottom-row parked vehicles).

<p align="center">
  <img src="images/scene2_corridor_6cam_real.jpg" width="900" alt="Scene 2 Real-World 6-Camera Surround View">
</p>
<p align="center"><b>Scene 2 (a).</b> Real-world synchronized 6-camera surround images (<code>Cam0</code>–<code>Cam5</code>) along the 42 m outdoor corridor.</p>

<p align="center">
  <img src="images/scene2_corridor_hero.jpg" width="900" alt="Scene 2 42m Corridor 3D Panoptic Map V3">
</p>
<p align="center"><b>Scene 2 (b).</b> 42 m ghost-free 3D RGB & panoptic reconstruction (<code>1,412,888</code> real points, <code>38</code> aligned 3D vehicle OBBs, zero overlap / zero double-merge).</p>

---

## 4. Repository Structure & Dataset Format

### Repository Layout
```text
NCUT-6Cam-LiDAR-Panoptic/
├── acquisition/               # Multimodal data acquisition GUI/CLI (HDL-32E + 6×MVS + XINJE PLC)
├── panoptic_pipeline/         # 6-Cam + LiDAR 3D panoptic pipeline, lift/SLAM builders & Open3D viewer
├── calibration/               # Unified 6-camera + HDL-32E (ROS REP-103) calibration (JSON & KITTI txt)
├── images/                    # Workstation UI & scene showcase figures
├── LICENSE                    # MIT License
└── README.md
```

### SemanticKITTI-Compatible Dataset Layout (in Release Archives)
Each extracted dataset archive follows the official **SemanticKITTI** binary convention plus visualization-ready `.ply` exports:
```text
<Dataset_Root>/
├── panoptic_manifest.json              # Scene metrics, pose/cleaning stats & class counts
├── semantic-kitti-6cam.yaml            # Class ontology & color map
├── showcase/                           # High-resolution summary figures
└── sequences/00/
    ├── calib.txt                       # KITTI P0..P5 & Tr_velo_to_cam matrices
    ├── calib_6cam.json                 # Full 6-camera intrinsics, distortion & extrinsics
    ├── times.txt                       # Frame timestamps
    ├── image_0/ .. image_5/            # Synchronized 6-camera JPG frames (3072×2048)
    ├── velodyne/000000.bin             # float32 [x, y, z, intensity] point cloud
    ├── labels/000000.label             # uint32 = (instance_id << 16) | (semantic_id & 0xFFFF)
    └── panoptic_ply/
        ├── global_360_rgb.ply          # 6-camera blended true-color point cloud
        ├── global_360_semantic.ply     # Semantic-colored point cloud
        ├── global_360_panoptic.ply     # Panoptic (thing instance + stuff) point cloud
        ├── global_360_bboxes.ply       # Aligned 3D OBB wireframes
        └── global_360_instances.json   # Per-instance 3D OBB center, dimensions, yaw & metadata
```

---

## 5. Quick Start

### A. Data Acquisition Workstation (`acquisition/`)
```powershell
cd acquisition
pip install -r requirements.txt

# Launch GUI in offline simulation mode (no physical sensors required)
python app_gui.py --sim

# Launch GUI for real hardware (Velodyne HDL-32E + 6× Hikrobot MVS + PLC COM7)
python app_gui.py
```
> See [acquisition/README.md](acquisition/README.md) for network setup, GigE `GevSCPD` tuning, and PyInstaller standalone `.exe` packaging (`build_exe.spec`).

### B. 6-Cam + LiDAR 3D Panoptic Pipeline & 3D Viewer (`panoptic_pipeline/`)
```powershell
cd panoptic_pipeline
pip install -r requirements.txt

# Launch interactive GUI workstation
python panoptic_gui.py

# Interactive Open3D viewer on an extracted Release dataset
# Keys: [1] RGB  [2] Semantic  [3] Panoptic  [4] Instances  [B] Toggle 3D OBBs
python view_panoptic_3d.py D:\KITTI6Cam_Panoptic_Today_154918_Corridor38m

# CLI: Run vertical-lift or 10Hz corridor SLAM panoptic reconstruction
python vertical_lift_panoptic.py --input <kitti_seq_dir> --output <out_dir>
python corridor_slam_panoptic.py --input <kitti_seq_dir> --pcap <raw_hdl32e.pcap> --output <out_dir>
```
> Calibration conventions (including the `+90°` Z-axis transform between VeloView and ROS REP-103) are documented in [calibration/README.md](calibration/README.md).

---

## 6. Related Publications & Citation

If you use this acquisition toolkit, calibration workflow, or dataset in your research, please consider citing our lab's related works:

1. Wei Song*, Dechao Li, Su Sun, Xinghui Xu, and Guidong Zu*, *"Registration for 3-D LiDAR Datasets using Pyramid Reference Object"*, **IEEE Transactions on Instrumentation and Measurement**, 2023. `doi: 10.1109/TIM.2023.3300410`
2. Wei Song, Zhen Liu, Ying Guo, Su Sun, Guidong Zu, and Maozhen Li, *"DGPolarNet: Dynamic Graph Convolution Network for LiDAR Point Cloud Semantic Segmentation on Polar BEV"*, **Remote Sensing**, Vol. 14, No. 15: 3825, 2022. `https://doi.org/10.3390/rs14153825`
3. Wei Song, Dechao Li, Su Sun, Lingfeng Zhang, Yu Xin, Yunsick Sung, and Ryong Choi, *"2D&3DHNet for 3D Object Classification in LiDAR Point Cloud"*, **Remote Sensing**, Vol. 14, No. 13: 3146, 2022. `https://doi.org/10.3390/rs14133146`

---

## 7. Principal Investigator & Lab

- **Principal Investigator**: Wei Song (`sw@ncut.edu.cn`)
- **Lab**: InteractiveLab, School of Information Science and Technology, North China University of Technology (NCUT) — [NCUT-InteractiveLab](https://github.com/NCUT-InteractiveLab)
