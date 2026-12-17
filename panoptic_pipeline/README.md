# KITTI-6Cam 3D Panoptic Segmentation Studio

6-Camera Surround Rig (`6× Hikrobot MV-CB060-10GC-S`) + `Velodyne HDL-32E` 360° Global 3D Panoptic Segmentation & SemanticKITTI Dataset Production Pipeline.

## Core Pipeline
1. **6-Camera Full 360° LiDAR Projection & RGB Mapping**: Occlusion-aware Z-buffer visibility filtering + optical-center quality weighting across camera overlap seams (`96.3%` full 360° point coverage).
2. **Synchronous 6-Camera YOLOv11-seg Inference**: High-resolution GPU-batched (`imgsz=1280`, `retina_masks=True`) 2D semantic + instance segmentation across all 6 cameras simultaneously.
3. **3D Occlusion-Aware Lifting + DBSCAN Denoising**: Eroded-core foreground lifting + adaptive 3D DBSCAN clustering eliminates background wall label bleed.
4. **Cross-Camera 3D Instance Fusion (Must-Not-Link Graph Constraint)**: Merges the same physical object observed across adjacent 60° camera seams into a single unified global 3D `instance_id`, while enforcing same-camera must-not-link constraints so side-by-side objects stay cleanly separated.
5. **Geometric Stuff Segmentation**: RANSAC ground plane + surface normal classification (`floor`, `wall`, `ceiling`, `desk_cabinet`) yields 100% panoptic coverage.
6. **Official SemanticKITTI Binary Format**:
   - `velodyne/%06d.bin` (`float32 [x, y, z, intensity]`)
   - `labels/%06d.label` (`uint32 = (instance_id << 16) | (semantic_id & 0xFFFF)`)
   - `image_0..5/%06d.jpg`, `calib.txt`, `calib_6cam.json`, `times.txt`, `semantic-kitti-6cam.yaml`

## Quick Start
- **GUI Workstation**: Double-click `run_panoptic_gui.bat`
- **Interactive 3D Viewer**: Double-click `view_3d_panoptic.bat` (keys `1`=RGB, `2`=Semantic, `3`=Panoptic, `4`=Instances, `B`=3D BBoxes)
- **CLI Batch Mode**:
  ```bash
  python panoptic_3d_pipeline.py --input <kitti_seq_dir> --output <output_dir>
  python render_panoptic_showcase.py <output_dir>
  ```
