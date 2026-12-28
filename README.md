<div align="center">

<img src="desktop_app/assets/logo_220.png" alt="YOLOv8 DSR Studio Logo" width="148" />

# YOLOv8 · DSR Studio — Desktop Application (v2.0)

**Real-Time 16-Class Object Detection, Monocular 3D Localization & Proximity Ranking for Domestic Service Robots**

*BSCS Final Year Project Companion Repository · Mubbara Hussain · NCBA&E Sub-Campus Rahim Yar Khan*

[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-facc15?style=for-the-badge&logo=github&logoColor=171300)](https://github.com/mubbara01/yolov8-dsr-desktop-studio/releases/tag/v1.0.0)
[![Python 3.10–3.13](https://img.shields.io/badge/Python-3.10%E2%80%933.13-171300?style=for-the-badge&logo=python&logoColor=facc15)](https://www.python.org/)
[![Platform Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11-fde047?style=for-the-badge&logo=windows&logoColor=171300)](#quick-start)
[![License MIT](https://img.shields.io/badge/License-MIT-047857?style=for-the-badge)](LICENSE)

[Main FYP Thesis & Training Repo](https://github.com/mubbara01/real-time-yolov8-domestic-service-robots) · [Download `best.pt` Weights](https://github.com/mubbara01/yolov8-dsr-desktop-studio/releases/tag/v1.0.0) · [Deployment Guide](README_DEPLOY.md)

</div>

---

## Overview

**YOLOv8 · DSR Studio** is the standalone **Windows Desktop Edition** built for the BSCS Final Year Project *"Real-Time Object Detection with Improved YOLOv8 for Domestic Service Robots."*

Designed with a high-contrast **Industrial Yellow** perception console, it lets users run trained **YOLOv8m-Det** (16 household beverage classes) locally on **images/screenshots**, **videos**, and **live webcams** — with monocular 3D camera coordinates `(X, Y, Z)`, proximity ranking, full-screen monitoring, automatic export saving, and one-click PyInstaller `.exe` packaging.

| Test mAP@50 | F1-Score | Precision | Recall | Classes | GPU Bench |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.9524** | **97.71%** | **96.70%** | **98.74%** | **16 ADL Beverages** | **44.9 FPS** (`22.3 ms`) |

*Metrics evaluated on the held-out test split (347 images, 951 ground-truth boxes) of `rosd/final_hr` v1 (epoch 89 `best.pt`). On a CPU-only laptop (Intel Core i5-1235U), live 640×480 webcam inference runs at ~2.8 FPS.*

---

## Key Features

- **Branded Homepage / Logo Screen** — Custom `YOLOV8 · DSR` emblem, verified metrics strip, thesis info, and quick-launch cards for **Image / Screenshot**, **Video Detection**, and **Live Webcam**.
- **3 Input Modes**
  - **Image / Screenshot** — JPG, PNG, WebP, BMP (Unicode-safe Windows paths) with auto-saved annotated PNG output.
  - **Video Playback** — MP4, AVI, MOV, MKV, WebM, M4V with progress bar, Pause/Resume, Frame Skip (`1–10×`), and auto-saved annotated MP4.
  - **Live Webcam (v2.0)** — Multi-backend Windows capture (`CAP_MSMF` → `CAP_DSHOW` → `CAP_ANY`), `CAP_PROP_BUFFERSIZE = 1` for low latency, camera index selector (`0–3`), **Scan (`🔍`)** auto-detection, resolution switcher (`640×480 Fast` / `1280×720 HD`), automatic snapshot preview on selection, warmup & dropped-frame recovery (up to 20 transient read failures), safe `VideoWriter` FPS clamping (fixes DirectShow `-1.0` FPS), and thread-safe stream restart.
- **Adaptive HUD Overlay**
  - Full 4K thesis HUD (`core.render_frame`) for wide video frames (`≥ 1600 px`).
  - Clean, unclipped **Compact HUD** (`_annotate_compact`) automatically applied below `1600 px` (ideal for `640×480` and `1280×720` webcam feeds without covering the scene).
  - Toggleable full HUD vs. minimal box overlay directly from the sidebar.
- **5-Column Proximity Ranking & 3D Localization** — Live sorted table (`#`, `Class`, `Conf`, `Dist`, `Zone`) plus nearest-object `(X, Y, Z)` readout in camera coordinates using uniform square-pixel intrinsics (`fx = fy`).
- **True Full-Screen Detection Mode** — Click **`⛶ Full Screen`**, double-click the preview screen, or press **`F11`**. Floating control bar supports Pause/Resume, Snapshot, Stop, and **`Esc`** to exit.
- **Clear Save Destination & Auto-Save** — Always displays the active `Save To` folder, lets you pick a new folder (`Change Save Folder…`), auto-saves annotated outputs, and displays a completion dialog with **`Open File`**, **`Show in Folder`**, and **`Save Copy As…`**.
- **Scrollable Sidebar** — Zero clipped controls even on smaller laptop screens.
- **Self-Test Diagnostic & Logging** — Built-in `--self-test-webcam` headless check plus timestamped logs in `desktop_app/outputs/studio.log`.

---

## Repository Structure

```text
yolov8-dsr-desktop-studio/
├── README.md                            # Project overview, setup & usage
├── README_DEPLOY.md                     # Deployment, portability & packaging guide
├── LICENSE                              # MIT License (+ CC BY 4.0 dataset note)
├── .gitignore                           # Excludes build/, dist/, outputs/, *.pt, .venv/
├── samples/
│   ├── README.md                        # Sample media descriptions & class coverage
│   ├── sample_videos/                   # Compact H.264 demo clips (ready for quick testing)
│   └── sample_images/                   # 6 multi-object scenes covering all 16/16 classes
└── desktop_app/
    ├── bottle_pose_gui.py               # v2.0 Tkinter Studio GUI (Homepage, Webcam, Fullscreen, Auto-Save)
    ├── realtime_bottle_pose2.py         # Core detection, 3D localization & 4K HUD engine
    ├── Launch_Desktop_Studio.bat        # One-click Windows launcher (auto-installs Python/venv/deps)
    ├── build_exe.bat                    # PyInstaller builder for standalone portable .exe
    ├── YOLOv8_DSR_Studio.spec           # PyInstaller specification file
    ├── requirements.txt                 # Python runtime dependencies
    ├── assets/                          # Custom PNG logos & multi-size Windows app_icon.ico
    ├── weights/                         # Place best.pt here (download from Releases v1.0.0)
    └── outputs/                         # Default save folder for annotated PNG/MP4 exports & logs
```

> **Note:** Compiled PyInstaller outputs (`desktop_app/build/`, `desktop_app/dist/`), runtime exports (`desktop_app/outputs/`), and the 52.1 MB model checkpoint (`desktop_app/weights/best.pt`) are intentionally excluded from git history. Download `best.pt` from **[Releases v1.0.0](https://github.com/mubbara01/yolov8-dsr-desktop-studio/releases/tag/v1.0.0)** and rebuild the portable `.exe` anytime via `build_exe.bat`.

---

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/mubbara01/yolov8-dsr-desktop-studio.git
cd yolov8-dsr-desktop-studio
```

### 2. Download the trained model weights (`best.pt`)
Download `best.pt` (`52,056,210 B`, SHA-256 prefix `edbc88fbbcf1f68a`) from **[Releases v1.0.0](https://github.com/mubbara01/yolov8-dsr-desktop-studio/releases/tag/v1.0.0)** and place it at:

```text
desktop_app/weights/best.pt
```

PowerShell one-liner:
```powershell
Invoke-WebRequest -Uri "https://github.com/mubbara01/yolov8-dsr-desktop-studio/releases/download/v1.0.0/best.pt" -OutFile "desktop_app\weights\best.pt"
```

### 3. Launch the Desktop Studio (Windows)

**Option A — One-Click Launcher *(Recommended)***
Double-click:
```text
desktop_app\Launch_Desktop_Studio.bat
```
- If a bundled `YOLOv8_DSR_Studio.exe` is present, it starts immediately.
- Otherwise, on a fresh Windows PC, it automatically checks/installs Python 3.12 (via `winget` or the official python.org installer), creates an isolated `.venv`, installs `requirements.txt`, and launches `bottle_pose_gui.py`.

**Option B — Manual Python Setup**
```powershell
cd desktop_app
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python bottle_pose_gui.py
```

**Option C — Build a Standalone Portable `.exe` (PyInstaller)**
```text
desktop_app\build_exe.bat
```
Outputs `desktop_app\dist\YOLOv8_DSR_Studio\YOLOv8_DSR_Studio.exe`. Copy or zip the entire `YOLOv8_DSR_Studio` folder to any Windows 10/11 PC to run without Python installed.

---

## Sample Media (`samples/`)

Ready-to-use test clips and images are included directly in the repository so you can test the Desktop Studio immediately after cloning:

<p align="center">
  <img src="samples/sample_images/sample_02_tabletop_frame.jpg" alt="Sample Tabletop Beverage Scene" width="640" />
</p>

- **`samples/sample_videos/`** — 2 compact H.264 MP4 clips (`960×540`, ~`15 FPS`, ~`10 s` each, `8.7 MB` and `9.6 MB`, **12 detections** on midpoint frames).
- **`samples/sample_images/`** — 6 crisp multi-object scenes (2 `1280×720` video frames + 4 `640×640` held-out test-split images) detecting **9–13 objects each** and collectively covering all **16/16 classes**.

See [`samples/README.md`](samples/README.md) for full details.

---

## Standalone CLI Engine

You can also run the core detection & 4K HUD engine directly from the command line:

```bash
cd desktop_app
python realtime_bottle_pose2.py --video "../samples/sample_videos/sample_02_tabletop_demo.mp4" --skip 2 --conf 0.35
```

Add `--no_record` to disable automatic MP4 recording.

---

## Live Webcam Diagnostics & Troubleshooting

Run the headless self-test to verify camera capture, YOLO inference, compact HUD rendering, and MP4 recording:

```powershell
# From source:
python desktop_app\bottle_pose_gui.py --self-test-webcam

# From built standalone executable:
desktop_app\dist\YOLOv8_DSR_Studio\YOLOv8_DSR_Studio.exe --self-test-webcam
```

Logs are written to `desktop_app/outputs/studio.log` and `desktop_app/outputs/webcam_selftest.log`.

- **Camera fails to open:** Close apps locking the webcam (Zoom, Teams, Chrome, Windows Camera), enable **Windows Settings → Privacy & security → Camera → Let desktop apps access your camera**, check any physical privacy shutter, and click **`🔍`** in the app to scan indices `0–3`.
- **Slow live FPS on CPU:** Keep resolution at **`640×480 (Fast)`** and increase **Video Frame Skip** to `2–3` for smoother preview updates. An NVIDIA GPU with CUDA-enabled PyTorch unlocks real-time speed.

---

## Supported 16 ADL Beverage Classes

| ID | Class | ID | Class | ID | Class | ID | Class |
| :-: | :--- | :-: | :--- | :-: | :--- | :-: | :--- |
| 0 | `7up_can` | 4 | `fanta_bottle` | 8 | `pepsi_bottle` | 12 | `sprite_can` |
| 1 | `beer_can` | 5 | `juice_can` | 9 | `pepsi_can` | 13 | `tea_bottle` |
| 2 | `coke_bottle` | 6 | `milk_can` | 10 | `redbull_can` | 14 | `tea_can` |
| 3 | `coke_can` | 7 | `mirinda_can` | 11 | `sprite_bottle` | 15 | `water_bottle` |

---

## Related Repository & Credits

- **Thesis, Dataset Docs, Training Notebooks, Figures & Web Prototype:** [mubbara01/real-time-yolov8-domestic-service-robots](https://github.com/mubbara01/real-time-yolov8-domestic-service-robots)
- **Author:** Mubbara Hussain ([@mubbara01](https://github.com/mubbara01)) — `Saad01waqas@gmail.com`
- **Supervisor:** Prof. Dr. Muhammad Usman
- **Institution:** National College of Business Administration & Economics (NCBA&E), Sub-Campus Rahim Yar Khan (BSCS FYP 2026)
- **License:** Code & UI under **MIT License** · Dataset (`rosd/final_hr` v1) under **CC BY 4.0**
