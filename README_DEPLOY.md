# YOLOv8 · DSR Studio — Desktop Deployment & Packaging Guide

**BSCS Final Year Project:** *Real-Time Object Detection with Improved YOLOv8 for Domestic Service Robots*  
**Author:** Mubbara Hussain ([@mubbara01](https://github.com/mubbara01)) · **Supervisor:** Prof. Dr. Muhammad Usman  
**Institution:** NCBA&E Sub-Campus Rahim Yar Khan · 2026

---

## Package Contents

```text
YOLOv8_DSR_Production/
├── README.md                            # Main repository README
├── README_DEPLOY.md                     # This deployment & packaging guide
├── LICENSE                              # MIT License (+ CC BY 4.0 dataset note)
└── desktop_app/
    ├── bottle_pose_gui.py               # v2.0 GUI: Homepage, Image/Video/Webcam, Fullscreen, Auto-Save
    ├── realtime_bottle_pose2.py         # Core detection, monocular 3D localization & 4K HUD engine
    ├── assets/                          # Brand logos (PNG) & multi-size Windows icon (app_icon.ico)
    ├── weights/best.pt                  # Trained YOLOv8m-Det 16-class weights (52.1 MB, Release v1.0.0)
    ├── outputs/                         # Default folder for auto-saved annotated PNGs, MP4s & logs
    ├── requirements.txt                 # Python dependencies
    ├── Launch_Desktop_Studio.bat        # One-click Windows launcher (auto-installs Python/venv/deps)
    ├── build_exe.bat                    # PyInstaller script to build standalone portable .exe
    └── YOLOv8_DSR_Studio.spec           # PyInstaller spec file
```

---

## 1. Run on a Fresh Windows PC (Auto-Install Source Mode)

1. Copy or clone the repository and place `best.pt` at `desktop_app\weights\best.pt` (download from **[Release v1.0.0](https://github.com/mubbara01/yolov8-dsr-desktop-studio/releases/tag/v1.0.0)**).
2. Double-click **`desktop_app\Launch_Desktop_Studio.bat`**.
   - Checks for Python; if missing, attempts automatic installation of Python 3.12 via `winget` (or the official python.org installer).
   - Creates `.venv\` and installs `requirements.txt` on first run.
   - Launches `bottle_pose_gui.py` using `pythonw.exe`.

---

## 2. Build & Distribute a Standalone Portable `.exe` (No Python Required)

Run **`desktop_app\build_exe.bat`** on a Windows build machine.

- Output executable: `desktop_app\dist\YOLOv8_DSR_Studio\YOLOv8_DSR_Studio.exe`
- Bundles `assets\`, `weights\best.pt`, `ultralytics`, `torch`, `opencv-python`, `Pillow`, and `Launch_Studio.bat`.
- To deploy to another Windows 10/11 PC, copy or zip the **entire** `desktop_app\dist\YOLOv8_DSR_Studio\` folder (not just the `.exe` alone) and double-click `YOLOv8_DSR_Studio.exe`.

---

## 3. Feature & Usage Highlights

- **Homepage Logo Screen:** Shows the `YOLOV8 · DSR` emblem, verified metrics, thesis metadata, and quick-launch cards for Image/Screenshot, Video, and Live Webcam.
- **Live Webcam (v2.0):** Automatically previews the selected camera, supports `CAP_MSMF` → `CAP_DSHOW` → `CAP_ANY` fallback, `640×480 (Fast)` / `1280×720 (HD)` selector, camera scan (`🔍`) for indices `0–3`, low-latency buffering, transient frame-drop recovery, safe `VideoWriter` FPS clamping, and a responsive compact HUD.
- **Auto-Save & Exact File Path:** Always displays the active `Save To` folder, allows changing it (`Change Save Folder…`), auto-saves annotated outputs, and pops up a completion dialog with **`Open File`**, **`Show in Folder`**, and **`Save Copy As…`**.
- **Full-Screen View:** Click **`⛶ Full Screen`**, double-click the preview screen, or press **`F11`**. Press **`Esc`** to exit.
- **CPU Speed Tip:** Use `640×480 (Fast)` for webcam and set **Video Frame Skip** to `2` or `3` on laptops without an NVIDIA GPU.

---

## 4. Verify Webcam Capture After Deployment

```powershell
# Source mode:
python desktop_app\bottle_pose_gui.py --self-test-webcam

# Packaged .exe mode:
desktop_app\dist\YOLOv8_DSR_Studio\YOLOv8_DSR_Studio.exe --self-test-webcam
```

Check `outputs\studio.log` and `outputs\webcam_selftest.log` for backend, frame size, inference timing, and `VideoWriter` confirmation.

---

## License & Credits
Code and UI: **MIT License** · Dataset (`rosd/final_hr` v1): **CC BY 4.0**.  
Model SHA-256 prefix: `edbc88fbbcf1f68a` (`best.pt`, YOLOv8m-Det, 16 classes, epoch 89).  
Main FYP Repository: https://github.com/mubbara01/real-time-yolov8-domestic-service-robots
