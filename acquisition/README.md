# 升降平台多模态全景数据采集程序 (Velodyne HDL-32E + 6×海康 MVS)

对应文档：`项目文档.txt`（阶段一静态联合标定抓拍 + 阶段二多路同步采集与标准化导出 + 升降台动态高度 $\Delta h$ 记录）。

## 核心功能
1. **网络与设备一键诊断** (`network_diag.py`)
   - 检测本机有线/无线网卡、IPv4 子网配置、Meta/Clash TUN 干扰检测。
   - 实时探测 Velodyne HDL-32E UDP `2368` 数据包速率与源 IP。
   - 调用海康机器人 MVS SDK (`D:\MVS\Development\Samples\Python\MvImport`) 枚举全部 GigE / USB3 相机并校验子网一致性。
2. **Velodyne HDL-32E 零依赖 PCAP 录制 + 实时 BEV 预览** (`lidar_recorder.py`)
   - 纯 Python 监听 UDP `2368`（数据）+ `8308`（定位），直接封包生成标准 Ethernet/IPv4/UDP `libpcap v2.4` 文件（`YYYY-MM-DD-HH-MM-SS_Velodyne-HDL-32E-Data.pcap`），可直接被 `velodyne_decoder` 与 `VeloView` 读取。
   - 实时记录每圈点云主控时间戳与雷达微秒时间戳到 `lidar_scans.csv`。
3. **6 路海康 MV-CB060-10GC-S 工业相机同步采集** (`camera_manager.py`)
   - 自动匹配已知 6 路相机序列号（`DA4781827`, `DA4781843`, `DA7130249`, `DA7130251`, `DA9168307`, `DA9168310`）至 `Cam1`~`Cam6`。
   - 自动设置 GigE 最佳包大小 (`GevSCPSPacketSize`) 与包间延迟 (`GevSCPD`) 防止 6 路并发丢包。
   - 默认调用 MVS 原生硬件/SDK 录像 (`MV_CC_StartRecord` -> `MV-CB060-10GC-S(<SN>)/Video_YYYYMMDDHHMMSSfff.avi`)，自动回退 OpenCV MJPG AVI；同时逐帧记录高精度 `frame_timestamps.csv`。
4. **升降台动态高度 $\Delta h$ 记录 & 标定抓拍** (`lift_tracker.py`, `sync_coordinator.py`)
   - 支持手动高度设定、运动相位一键打点（开始上升 / 到达顶点 / 开始下降 / 停止归位）及可选 TCP 编码器读取，写入 `lift_height.csv`。
   - 支持 **静态标定抓拍**：一键同步抓拍 6 路全分辨率 `.jpg` + 单帧二进制 `.ply` 点云，可直接导入 MATLAB Lidar Camera Calibrator。
5. **阶段二同步数据标准化导出** (`exporter.py`)
   - 一键将 `.pcap` 转为带反射强度 `intensity` 的二进制 `.ply`（`processed_data/pointclouds_ply/`），按主机时间戳对齐并提取 6 路 `.jpg` 图像（`processed_data/images_undistorted/`），生成对齐索引表 `*_sync_pairs.csv`。

## 快速启动
- **图形界面（真实设备）**：双击 `run_gui.bat`
- **图形界面（离线模拟演示）**：双击 `run_gui_sim.bat`
- **一键网络与设备诊断**：双击 `run_diag.bat`
- **命令行采集示例**：
  ```powershell
  python cli_acquire.py diag
  python cli_acquire.py record --duration 15 --tag test_run --auto-export
  ```
