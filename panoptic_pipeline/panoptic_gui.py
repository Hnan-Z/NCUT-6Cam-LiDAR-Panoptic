"""
6-Camera + LiDAR 3D Panoptic Dataset Builder GUI (SemanticKITTI Format).

Designed for one-click dataset production & visual QC (ready for PyInstaller .exe & GitHub release).
Uses Python stdlib tkinter + Pillow so it runs directly inside the CUDA RTX GPU environment.
"""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from panoptic_3d_pipeline import find_default_yolo_weights, run_panoptic_pipeline
from render_panoptic_showcase import render_all_showcase_figures


APP_TITLE = "KITTI-6Cam 3D Panoptic Dataset Studio (6相机+雷达全局全景分割工作站)"
DEFAULT_INPUT = r"D:\catchData_KITTI\sequences\05"
DEFAULT_OUTPUT = r"D:\KITTI6Cam_Panoptic_Today_154618"
DEFAULT_CALIB = str(Path(__file__).parent / "calib_6cam_today_ros90.json")


class PanopticStudioGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1420x880")
        self.minsize(1180, 740)
        self.configure(bg="#0f141e")

        self._running = False
        self._photo_refs = {}

        self._init_style()
        self._build_ui()
        # Automatically load existing showcase if DEFAULT_OUTPUT already has results
        if (Path(DEFAULT_OUTPUT) / "showcase" / "03_kitti_panoptic_3d_overview.png").exists():
            self.after(200, lambda: self._load_results_into_tabs(Path(DEFAULT_OUTPUT)))

    def _init_style(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background="#0f141e")
        style.configure("Card.TFrame", background="#171f2e", relief="flat")
        style.configure("TLabel", background="#0f141e", foreground="#e6edf7", font=("Microsoft YaHei UI", 10))
        style.configure("Card.TLabel", background="#171f2e", foreground="#e6edf7", font=("Microsoft YaHei UI", 10))
        style.configure("Header.TLabel", background="#171f2e", foreground="#5ce1e6", font=("Microsoft YaHei UI", 12, "bold"))
        style.configure("TButton", background="#243148", foreground="#f0f5ff", font=("Microsoft YaHei UI", 10, "bold"), padding=6)
        style.map("TButton", background=[("active", "#2f4366")])
        style.configure("Accent.TButton", background="#1f7ae0", foreground="#ffffff", font=("Microsoft YaHei UI", 10, "bold"), padding=8)
        style.map("Accent.TButton", background=[("active", "#2c8cf5")])
        style.configure("TNotebook", background="#0f141e", borderwidth=0)
        style.configure("TNotebook.Tab", background="#1c2638", foreground="#b8c7de", padding=[14, 7], font=("Microsoft YaHei UI", 10, "bold"))
        style.map("TNotebook.Tab", background=[("selected", "#1f7ae0")], foreground=[("selected", "#ffffff")])
        style.configure("Treeview", background="#141b27", foreground="#e6edf7", fieldbackground="#141b27", rowheight=26, font=("Consolas", 10))
        style.configure("Treeview.Heading", background="#202c40", foreground="#7cdbff", font=("Microsoft YaHei UI", 10, "bold"))
        style.configure("Horizontal.TProgressbar", troughcolor="#1c2638", background="#24c48e", thickness=14)

    def _build_ui(self) -> None:
        # Top Configuration Card
        top = ttk.Frame(self, style="Card.TFrame", padding=12)
        top.pack(fill=tk.X, padx=12, pady=(10, 6))

        ttk.Label(top, text="6相机 + 32线雷达 全局3D全景分割数据集生产工具 (SemanticKITTI格式)", style="Header.TLabel").grid(
            row=0, column=0, columnspan=7, sticky="w", pady=(0, 8)
        )

        # Row 1: Input & Output dirs
        self.var_input = tk.StringVar(value=DEFAULT_INPUT)
        self.var_output = tk.StringVar(value=DEFAULT_OUTPUT)
        self.var_weights = tk.StringVar(value=find_default_yolo_weights())
        self.var_calib = tk.StringVar(value=DEFAULT_CALIB if os.path.isfile(DEFAULT_CALIB) else "")
        self.var_conf = tk.DoubleVar(value=0.25)
        self.var_imgsz = tk.IntVar(value=1280)
        self.var_dense = tk.BooleanVar(value=True)

        self._add_path_row(top, 1, "原始数据目录:", self.var_input, is_dir=True, col_start=0)
        self._add_path_row(top, 1, "输出数据集目录:", self.var_output, is_dir=True, col_start=3)
        self._add_path_row(top, 2, "YOLO分割权重:", self.var_weights, is_dir=False, col_start=0)
        self._add_path_row(top, 2, "标定JSON(可选):", self.var_calib, is_dir=False, col_start=3)

        # Row 3: Params + Action Buttons
        ctrl = ttk.Frame(top, style="Card.TFrame")
        ctrl.grid(row=3, column=0, columnspan=7, sticky="ew", pady=(10, 0))

        ttk.Label(ctrl, text="置信度:", style="Card.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        tk.Spinbox(
            ctrl, from_=0.10, to=0.90, increment=0.02, textvariable=self.var_conf, width=6,
            bg="#0f141e", fg="#ffffff", insertbackground="#ffffff", relief="flat"
        ).pack(side=tk.LEFT, padx=(0, 14))

        ttk.Label(ctrl, text="推理尺寸:", style="Card.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Combobox(ctrl, textvariable=self.var_imgsz, values=[640, 960, 1280, 1536], width=6, state="readonly").pack(
            side=tk.LEFT, padx=(0, 14)
        )

        tk.Checkbutton(
            ctrl, text="多帧融合360°稠密全局点云", variable=self.var_dense,
            bg="#171f2e", fg="#e6edf7", selectcolor="#1f7ae0", activebackground="#171f2e",
            activeforeground="#ffffff", font=("Microsoft YaHei UI", 10)
        ).pack(side=tk.LEFT, padx=(0, 18))

        self.btn_run = ttk.Button(ctrl, text="🚀 一键生成 3D 全景分割数据集", style="Accent.TButton", command=self._on_run)
        self.btn_run.pack(side=tk.LEFT, padx=(0, 10))

        self.btn_3d = ttk.Button(ctrl, text="🧊 3D交互查看点云 (Open3D)", command=self._on_open_3d)
        self.btn_3d.pack(side=tk.LEFT, padx=(0, 10))

        self.btn_open_dir = ttk.Button(ctrl, text="📂 打开输出目录", command=self._on_open_folder)
        self.btn_open_dir.pack(side=tk.LEFT)

        # Progress bar + status
        pbar_row = ttk.Frame(self, padding=(12, 2))
        pbar_row.pack(fill=tk.X)
        self.progress = ttk.Progressbar(pbar_row, mode="determinate", maximum=100)
        self.progress.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 12))
        self.var_status = tk.StringVar(value="就绪 | 已加载示例结果，可直接查看或重新运行")
        ttk.Label(pbar_row, textvariable=self.var_status).pack(side=tk.RIGHT)

        # Main Preview Notebook
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill=tk.BOTH, expand=True, padx=12, pady=(4, 10))

        self.tab_hero = self._make_image_tab("★ 论文级 360° 全景总图 (Hero)")
        self.tab_overview = self._make_image_tab("3D 全景分割总览 (KITTI风格)")
        self.tab_closeups = self._make_image_tab("3D 多视角特写")
        self.tab_yolo = self._make_image_tab("6相机同步 YOLO 全局实例分割")
        self.tab_proj = self._make_image_tab("6相机全点云深度映射")

        # Instance table tab
        tab_tbl = ttk.Frame(self.nb)
        self.nb.add(tab_tbl, text="3D 全局实例明细表")
        cols = ("id", "class", "points", "conf", "fused", "cameras", "center", "extent")
        self.tree = ttk.Treeview(tab_tbl, columns=cols, show="headings")
        headers = [
            ("id", "实例ID", 70),
            ("class", "语义类别", 130),
            ("points", "3D点数", 90),
            ("conf", "置信度", 80),
            ("fused", "跨相机融合", 100),
            ("cameras", "观测相机", 210),
            ("center", "3D中心 (x,y,z m)", 220),
            ("extent", "3D尺寸 (dx,dy,dz m)", 220),
        ]
        for cid, txt, w in headers:
            self.tree.heading(cid, text=txt)
            self.tree.column(cid, width=w, anchor="center")
        ysb = ttk.Scrollbar(tab_tbl, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=ysb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ysb.pack(side=tk.RIGHT, fill=tk.Y)

        # Log tab
        tab_log = ttk.Frame(self.nb)
        self.nb.add(tab_log, text="运行日志")
        self.txt_log = tk.Text(tab_log, bg="#0b0f17", fg="#a9d1ff", font=("Consolas", 10), relief="flat", padx=10, pady=10)
        self.txt_log.pack(fill=tk.BOTH, expand=True)

        top.columnconfigure(1, weight=1)
        top.columnconfigure(4, weight=1)

    def _add_path_row(self, parent, row: int, label: str, var: tk.StringVar, is_dir: bool, col_start: int) -> None:
        ttk.Label(parent, text=label, style="Card.TLabel").grid(row=row, column=col_start, sticky="e", padx=(4, 6), pady=4)
        ent = tk.Entry(parent, textvariable=var, bg="#0f141e", fg="#eef4ff", insertbackground="#ffffff", relief="flat", font=("Consolas", 10))
        ent.grid(row=row, column=col_start + 1, sticky="ew", padx=(0, 6), pady=4, ipady=4)
        cmd = (lambda v=var: self._pick_dir(v)) if is_dir else (lambda v=var: self._pick_file(v))
        ttk.Button(parent, text="浏览", width=6, command=cmd).grid(row=row, column=col_start + 2, padx=(0, 12), pady=4)

    def _pick_dir(self, var: tk.StringVar) -> None:
        p = filedialog.askdirectory(initialdir=var.get() or "D:\\")
        if p:
            var.set(p)

    def _pick_file(self, var: tk.StringVar) -> None:
        p = filedialog.askopenfilename(initialdir=str(Path(var.get()).parent) if var.get() else "D:\\")
        if p:
            var.set(p)

    def _make_image_tab(self, title: str) -> tk.Label:
        frame = ttk.Frame(self.nb)
        self.nb.add(frame, text=title)
        lbl = tk.Label(frame, bg="#0b0f17", fg="#8fa3bf", text="暂无预览图，请先点击运行生成", font=("Microsoft YaHei UI", 12))
        lbl.pack(fill=tk.BOTH, expand=True)
        return lbl

    def _log(self, msg: str) -> None:
        self.txt_log.insert(tk.END, msg + "\n")
        self.txt_log.see(tk.END)

    def _on_run(self) -> None:
        if self._running:
            return
        in_dir = self.var_input.get().strip()
        out_dir = self.var_output.get().strip()
        if not in_dir or not os.path.isdir(in_dir):
            messagebox.showerror("输入错误", f"原始数据目录不存在:\n{in_dir}")
            return
        if not out_dir:
            messagebox.showerror("输出错误", "请指定输出数据集目录")
            return

        self._running = True
        self.btn_run.configure(state=tk.DISABLED)
        self.progress["value"] = 0
        self.txt_log.delete("1.0", tk.END)

        def worker():
            try:
                def cb(pct: int, msg: str):
                    self.after(0, lambda p=pct, m=msg: self._update_progress(p, m))

                run_panoptic_pipeline(
                    dataset_dir=in_dir,
                    output_dir=out_dir,
                    calib_json=self.var_calib.get().strip() or None,
                    yolo_weights=self.var_weights.get().strip() or None,
                    imgsz=int(self.var_imgsz.get()),
                    conf=float(self.var_conf.get()),
                    build_global_dense=bool(self.var_dense.get()),
                    progress_cb=cb,
                )
                cb(94, "正在渲染 KITTI 风格 3D 全景可视化对比图...")
                render_all_showcase_figures(out_dir)
                cb(100, "全部完成！已生成标准 SemanticKITTI-6Cam 全景数据集")
                self.after(0, lambda: self._load_results_into_tabs(Path(out_dir)))
            except Exception as e:
                self.after(0, lambda err=str(e): messagebox.showerror("运行失败", err))
                self.after(0, lambda err=str(e): self._log(f"[ERROR] {err}"))
            finally:
                self._running = False
                self.after(0, lambda: self.btn_run.configure(state=tk.NORMAL))

        threading.Thread(target=worker, daemon=True).start()

    def _update_progress(self, pct: int, msg: str) -> None:
        self.progress["value"] = pct
        self.var_status.set(f"{pct}% | {msg}")
        self._log(f"[{pct:3d}%] {msg}")

    def _set_tab_image(self, lbl: tk.Label, key: str, img_path: Path) -> None:
        if not img_path.exists():
            return
        im = Image.open(img_path)
        max_w = max(900, self.winfo_width() - 60)
        max_h = max(520, self.winfo_height() - 250)
        im.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        tk_img = ImageTk.PhotoImage(im)
        self._photo_refs[key] = tk_img
        lbl.configure(image=tk_img, text="")

    def _load_results_into_tabs(self, out_dir: Path) -> None:
        vis = out_dir / "showcase"
        self._set_tab_image(self.tab_hero, "hero", vis / "05_hero_paper_figure.png")
        self._set_tab_image(self.tab_overview, "overview", vis / "03_kitti_panoptic_3d_overview.png")
        self._set_tab_image(self.tab_closeups, "closeups", vis / "04_panoptic_3d_closeup_views.png")
        self._set_tab_image(self.tab_yolo, "yolo", vis / "02_6cam_yolo_global_instances.jpg")
        self._set_tab_image(self.tab_proj, "proj", vis / "01_6cam_lidar_projection.jpg")

        # Populate instance table
        for row in self.tree.get_children():
            self.tree.delete(row)
        inst_json = out_dir / "sequences" / "00" / "panoptic_ply" / "global_360_instances.json"
        if inst_json.exists():
            items = json.loads(inst_json.read_text(encoding="utf-8"))
            for it in items:
                self.tree.insert(
                    "",
                    tk.END,
                    values=(
                        f"#{it['instance_id']}",
                        it["class_name"],
                        it["num_points"],
                        f"{it['mean_conf']:.2f}",
                        "★ 跨相机融合" if it["cross_camera_fused"] else "单视角",
                        ", ".join(it["cameras"]),
                        f"({it['center'][0]:+.2f}, {it['center'][1]:+.2f}, {it['center'][2]:+.2f})",
                        f"({it['extent'][0]:.2f}, {it['extent'][1]:.2f}, {it['extent'][2]:.2f})",
                    ),
                )
            n_fused = sum(1 for x in items if x["cross_camera_fused"])
            self.var_status.set(f"已加载: {len(items)} 个全局 3D 实例 ({n_fused} 个跨相机融合) -> {out_dir}")

    def _on_open_3d(self) -> None:
        out_dir = self.var_output.get().strip()
        viewer = Path(__file__).parent / "view_panoptic_3d.py"
        if not (Path(out_dir) / "sequences" / "00" / "panoptic_ply" / "global_360_panoptic.ply").exists():
            messagebox.showwarning("未找到点云", f"请先生成数据集:\n{out_dir}")
            return
        subprocess.Popen([sys.executable, str(viewer), out_dir])

    def _on_open_folder(self) -> None:
        out_dir = self.var_output.get().strip()
        if os.path.isdir(out_dir):
            os.startfile(out_dir)


if __name__ == "__main__":
    app = PanopticStudioGUI()
    app.mainloop()
