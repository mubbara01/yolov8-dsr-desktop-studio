"""
YOLOv8 · DSR Studio — Production Desktop Application (v2.0)
=============================================================
BSCS Final Year Project: "Real-Time Object Detection with Improved YOLOv8
for Domestic Service Robots" — Mubbara Hussain (NCBA&E Rahim Yar Khan)

Features:
  - Branded Homepage / Logo Screen with quick launch cards
  - Upload Screenshot / Image, Upload Video, or Live Webcam (Cam 0)
  - Scrollable control panel (zero clipping at any laptop resolution)
  - Live Save-To destination readout + Change Folder + Auto-Save after run
  - Completion dialog showing exact saved path + Open File / Show in Folder / Save As
  - True Full-Screen Detection View (F11 or button, Esc to exit) + floating controls
  - 5-column Proximity Ranking table (#, Class, Conf, Dist, Zone) + 3D (X, Y, Z)
  - Unicode-safe Windows paths, uniform square-pixel intrinsics (fx = fy)
"""

import os
import sys
import time
import shutil
import traceback
import subprocess
import threading
from collections import deque
from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO

if getattr(sys, "frozen", False):
    BUNDLE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    APP_DIR = os.path.dirname(sys.executable)
    # In PyInstaller --windowed builds stdout/stderr are None; avoid AttributeError in YOLO/tqdm logs
    _log_dir = os.path.join(APP_DIR, "outputs")
    os.makedirs(_log_dir, exist_ok=True)
    if sys.stdout is None:
        sys.stdout = open(os.path.join(_log_dir, "studio.log"), "a", encoding="utf-8", buffering=1)
    if sys.stderr is None:
        sys.stderr = sys.stdout
else:
    BUNDLE_DIR = os.path.dirname(os.path.abspath(__file__))
    APP_DIR = BUNDLE_DIR

SCRIPT_DIR = BUNDLE_DIR
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import realtime_bottle_pose2 as core

# ── Industrial Yellow Palette ────────────────────────────────────────────────
BG_MAIN = "#fef3a8"       # sunlit yellow background
BG_SIDE = "#fde68a"       # golden sidebar band
BG_CARD = "#fffbeb"       # soft cream-yellow card
BG_HEADER = "#171300"     # deep espresso header
BG_PREVIEW = "#1c1705"    # dark warm canvas so HUD/colors pop
BORDER = "#c9a212"        # warm gold border
TEXT_DARK = "#171300"     # primary ink
TEXT_DIM = "#57480e"      # secondary ink
YELLOW_ACC = "#facc15"    # bright signal yellow
YELLOW_HDR = "#fde047"    # bright yellow table header
GREEN_OK = "#047857"
RED_STOP = "#b91c1c"

ASSETS_DIR = os.path.join(BUNDLE_DIR, "assets")
DEFAULT_MODEL = os.path.join(BUNDLE_DIR, "weights", "best.pt")
if not os.path.exists(DEFAULT_MODEL):
    DEFAULT_MODEL = core.DET_MODEL_PATH
DEFAULT_OUTPUT_DIR = os.path.join(APP_DIR, "outputs")

VIDEO_TYPES = [
    ("Video Files", "*.mp4 *.avi *.mov *.mkv *.webm *.m4v"),
    ("All Files", "*.*"),
]
IMAGE_TYPES = [
    ("Image / Screenshot Files", "*.jpg *.jpeg *.png *.webp *.bmp"),
    ("All Files", "*.*"),
]
MODEL_TYPES = [
    ("PyTorch / ONNX Weights", "*.pt *.onnx"),
    ("All Files", "*.*"),
]

WEBCAM_RESOLUTIONS = {
    "640×480 (Fast)": (640, 480),
    "1280×720 (HD)": (1280, 720),
}

LOG_PATH = os.path.join(DEFAULT_OUTPUT_DIR, "studio.log")


def log_event(msg: str):
    """Append timestamped diagnostic line to stdout and outputs/studio.log."""
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        if not getattr(sys, "frozen", False):
            os.makedirs(DEFAULT_OUTPUT_DIR, exist_ok=True)
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception:
        pass


def _quiet_cv2_logs():
    """Return previous OpenCV log level while silencing noisy probe warnings."""
    try:
        if hasattr(cv2, "utils") and hasattr(cv2.utils, "logging"):
            prev = cv2.utils.logging.getLogLevel()
            cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
            return prev
    except Exception:
        pass
    return None


def _restore_cv2_logs(prev):
    if prev is None:
        return
    try:
        cv2.utils.logging.setLogLevel(prev)
    except Exception:
        pass


def get_camera_backends():
    """Ordered camera backends (MSMF is ~2x faster & reports valid FPS on Win10/11)."""
    if sys.platform == "win32":
        return [
            ("MSMF", getattr(cv2, "CAP_MSMF", cv2.CAP_ANY)),
            ("DSHOW", getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY)),
            ("ANY", cv2.CAP_ANY),
        ]
    return [("ANY", cv2.CAP_ANY)]


def _read_warmup_frame(cap, max_reads: int = 12):
    """Read until a valid non-empty frame arrives (tolerates initial black AE frames)."""
    last_good = None
    for i in range(max_reads):
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            last_good = frame
            if float(frame.mean()) >= 2.0 or i >= 3:
                return True, frame
        time.sleep(0.05)
    return (last_good is not None), last_good


def open_webcam(index: int, req_w: int = 640, req_h: int = 480, retries: int = 12):
    """
    Robust cross-backend webcam opener.
    Returns (cap, first_frame, backend_name, error_msg).
    """
    attempts = []
    prev_lvl = _quiet_cv2_logs()
    try:
        for bname, bid in get_camera_backends():
            for try_req in ((req_w, req_h), (None, None)):
                cap = None
                try:
                    t0 = time.perf_counter()
                    cap = cv2.VideoCapture(index, bid)
                    if not cap.isOpened():
                        attempts.append(f"{bname}({try_req[0]}x{try_req[1]}): open=False")
                        if cap is not None:
                            cap.release()
                        # Don't retry native resolution if backend cannot open index at all
                        break
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                    if try_req[0] and try_req[1]:
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, try_req[0])
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, try_req[1])
                    ret, frame = _read_warmup_frame(cap, max_reads=retries)
                    ms = (time.perf_counter() - t0) * 1000.0
                    if ret and frame is not None and frame.size > 0:
                        fh, fw = frame.shape[:2]
                        raw_fps = cap.get(cv2.CAP_PROP_FPS)
                        log_event(
                            f"[WEBCAM] Opened cam #{index} via {bname} "
                            f"(actual={fw}x{fh}, prop_fps={raw_fps:.1f}, mean={frame.mean():.1f}, {ms:.0f}ms)"
                        )
                        return cap, frame, bname, ""
                    attempts.append(f"{bname}({try_req[0]}x{try_req[1]}): opened but read failed")
                    cap.release()
                except Exception as exc:
                    attempts.append(f"{bname}: {exc}")
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
    finally:
        _restore_cv2_logs(prev_lvl)

    detail = "; ".join(attempts) if attempts else "no backend available"
    msg = (
        f"Could not open Webcam #{index}.\n\n"
        "Troubleshooting tips:\n"
        "  • Close apps using the camera (Zoom, Teams, Chrome, Windows Camera).\n"
        "  • Check Windows Settings → Privacy & security → Camera (allow desktop apps).\n"
        "  • Try another camera index (e.g., 1 or 2) or click 'Scan' to detect cameras.\n"
        "  • Make sure a physical webcam shutter/Fn lock is not switched off.\n\n"
        f"Details: {detail}"
    )
    log_event(f"[WEBCAM] FAILED cam #{index}: {detail}")
    return None, None, "", msg


def probe_cameras(max_index: int = 4):
    """Return list of (index, backend_name, width, height) for working cameras."""
    found = []
    prev_lvl = _quiet_cv2_logs()
    try:
        for idx in range(max_index):
            for bname, bid in get_camera_backends():
                cap = None
                try:
                    cap = cv2.VideoCapture(idx, bid)
                    if not cap.isOpened():
                        if cap is not None:
                            cap.release()
                        continue
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                    ret, frame = _read_warmup_frame(cap, max_reads=6)
                    if ret and frame is not None and frame.size > 0:
                        fh, fw = frame.shape[:2]
                        found.append((idx, bname, fw, fh))
                        cap.release()
                        break
                    cap.release()
                except Exception:
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
    finally:
        _restore_cv2_logs(prev_lvl)
    return found


def imread_unicode(path: str):
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: str, img) -> bool:
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(path)
    return True


def make_intrinsics(fw: int, fh: int) -> np.ndarray:
    """Uniform square-pixel scaling (avoids 1.33x X skew on 16:9 inputs)."""
    scale = fw / 640.0
    fx = core.DEFAULT_FX * scale
    fy = core.DEFAULT_FY * scale
    return np.array([[fx, 0.0, fw / 2.0], [0.0, fy, fh / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def human_size(path: str) -> str:
    try:
        sz = os.path.getsize(path)
    except OSError:
        return "—"
    for unit in ("B", "KB", "MB", "GB"):
        if sz < 1024:
            return f"{sz:.1f} {unit}" if unit != "B" else f"{sz} B"
        sz /= 1024.0
    return f"{sz:.1f} TB"


def reveal_in_explorer(path: str):
    norm = os.path.normpath(path)
    if os.path.isfile(norm):
        if sys.platform == "win32":
            subprocess.Popen(["explorer", f"/select,{norm}"])
            return
        norm = os.path.dirname(norm)
    os.makedirs(norm, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(norm)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", norm])
    else:
        subprocess.Popen(["xdg-open", norm])


def open_file_default(path: str):
    norm = os.path.normpath(path)
    if not os.path.exists(norm):
        return
    if sys.platform == "win32":
        os.startfile(norm)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", norm])
    else:
        subprocess.Popen(["xdg-open", norm])


class BottlePoseGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("YOLOv8 · DSR Studio — Domestic Service Robots Perception System")
        self.root.geometry("1400x840")
        self.root.minsize(1100, 680)
        self.root.configure(bg=BG_MAIN)

        # Window icon
        ico_path = os.path.join(ASSETS_DIR, "app_icon.ico")
        if os.path.exists(ico_path) and sys.platform == "win32":
            try:
                self.root.iconbitmap(ico_path)
            except Exception:
                pass

        # Load brand logo PhotoImages (keep references alive!)
        self._logo_hero = self._load_logo("logo_220.png", (164, 164))
        self._logo_hdr = self._load_logo("logo_44.png", (36, 36))

        # State
        self.model = None
        self.loaded_model_path = None
        self.class_map = {}

        self.mode = tk.StringVar(value="image")          # "image" | "video" | "webcam"
        self.media_path = tk.StringVar(value="")
        self.cam_index_var = tk.StringVar(value="0")
        self.cam_res_var = tk.StringVar(value="640×480 (Fast)")
        self.model_path = tk.StringVar(value=DEFAULT_MODEL)
        self.output_dir = tk.StringVar(value=DEFAULT_OUTPUT_DIR)
        self.conf_var = tk.DoubleVar(value=core.CONF_THRESHOLD)
        self.skip_var = tk.IntVar(value=1)
        self.auto_save_var = tk.BooleanVar(value=True)
        self.show_hud_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Ready — choose an input source and click Run Detection.")
        self.metrics_var = tk.StringVar(value="Objects: 0   |   FPS: —   |   Frame: —")
        self.last_saved_var = tk.StringVar(value="No export saved yet")

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._cam_lock = threading.Lock()
        self._worker = None
        self._running = False
        self._run_id = 0
        self._cam_preview_token = 0
        self._pending_start = False
        self._cam_backend_name = ""
        self._last_annotated = None
        self._last_saved_path = None
        self._tk_img = None
        self._tk_fs_img = None
        self._preview_size = (640, 480)
        self._fs_win = None
        self._fs_lbl = None
        self._fs_info = None
        self._fs_pause_btn = None

        self._configure_styles()
        self._build_root_views()
        self.root.bind("<F11>", lambda _e: self._toggle_fullscreen())
        self.root.bind("<Escape>", self._on_escape)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Show branded Homepage first
        self._show_home()

    def _load_logo(self, filename: str, size: tuple):
        p = os.path.join(ASSETS_DIR, filename)
        if not os.path.exists(p):
            p = os.path.join(ASSETS_DIR, "logo.png")
        if not os.path.exists(p):
            return None
        try:
            im = Image.open(p).convert("RGBA").resize(size, Image.Resampling.LANCZOS)
            return ImageTk.PhotoImage(im)
        except Exception:
            return None

    # ── Styles ───────────────────────────────────────────────────────────────
    def _configure_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TProgressbar", troughcolor="#e8cf62", background="#171300", thickness=10, bordercolor=BORDER)
        style.configure(
            "Yellow.Treeview",
            background=BG_CARD,
            fieldbackground=BG_CARD,
            foreground=TEXT_DARK,
            rowheight=26,
            font=("Consolas", 9),
            borderwidth=0,
        )
        style.configure(
            "Yellow.Treeview.Heading",
            background=YELLOW_HDR,
            foreground=TEXT_DARK,
            font=("Segoe UI", 9, "bold"),
            relief="flat",
        )
        style.map("Yellow.Treeview", background=[("selected", YELLOW_ACC)], foreground=[("selected", TEXT_DARK)])

    # ── Root Views: Homepage + Studio ────────────────────────────────────────
    def _build_root_views(self):
        self.home_frame = tk.Frame(self.root, bg=BG_MAIN)
        self.studio_frame = tk.Frame(self.root, bg=BG_MAIN)
        self._build_home_view(self.home_frame)
        self._build_studio_view(self.studio_frame)

    def _show_home(self):
        self._cam_preview_token += 1
        if self._running:
            self._stop_run()
        self.studio_frame.pack_forget()
        self.home_frame.pack(fill="both", expand=True)

    def _open_studio(self, mode: str, auto_browse: bool = False):
        self.mode.set(mode)
        self.home_frame.pack_forget()
        self.studio_frame.pack(fill="both", expand=True)
        if mode == "image":
            self.mode_badge.config(text="MODE: IMAGE / SCREENSHOT")
            if auto_browse:
                self.root.after(80, self._upload_image)
        elif mode == "video":
            self.mode_badge.config(text="MODE: VIDEO PLAYBACK")
            if auto_browse:
                self.root.after(80, self._upload_video)
        else:
            self._select_webcam()

    def _btn(self, parent, text, cmd, bg=YELLOW_ACC, fg=TEXT_DARK, active="#eab308", **kw):
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=bg,
            fg=fg,
            activebackground=active,
            activeforeground=fg,
            relief="flat",
            bd=0,
            cursor="hand2",
            font=kw.pop("font", ("Segoe UI", 9, "bold")),
            padx=kw.pop("padx", 10),
            pady=kw.pop("pady", 7),
            highlightthickness=1,
            highlightbackground="#171300" if bg in (YELLOW_ACC, BG_HEADER) else BORDER,
            **kw,
        )

    # ── HOMEPAGE / LOGO SCREEN ───────────────────────────────────────────────
    def _build_home_view(self, parent):
        # Top dark accent stripe
        tk.Frame(parent, bg=BG_HEADER, height=8).pack(fill="x")

        # Subtle center container
        center = tk.Frame(parent, bg=BG_MAIN)
        center.pack(expand=True, fill="both", padx=36, pady=24)

        # Logo + Title Block
        hero = tk.Frame(center, bg=BG_MAIN)
        hero.pack(pady=(8, 12))

        if self._logo_hero is not None:
            tk.Label(hero, image=self._logo_hero, bg=BG_MAIN).pack(pady=(0, 14))

        tk.Label(
            hero,
            text="YOLOV8 · DSR  STUDIO",
            bg=BG_MAIN,
            fg=TEXT_DARK,
            font=("Segoe UI", 32, "bold"),
        ).pack()

        tk.Label(
            hero,
            text="Real-Time Object Detection with Improved YOLOv8 for Domestic Service Robots",
            bg=BG_MAIN,
            fg="#78350f",
            font=("Segoe UI", 14, "bold"),
        ).pack(pady=(4, 6))

        tk.Label(
            hero,
            text="Mubbara Hussain   ·   Supervisor: Prof. Dr. Muhammad Usman   ·   NCBA&E Sub-Campus Rahim Yar Khan (BSCS FYP 2026)",
            bg=BG_MAIN,
            fg=TEXT_DIM,
            font=("Consolas", 10),
        ).pack()

        # Verified Metrics Strip
        m_strip = tk.Frame(center, bg=BG_HEADER, padx=4, pady=4)
        m_strip.pack(pady=(18, 22))
        for val, lbl in [
            ("0.9524", "mAP@50 (Test)"),
            ("97.71%", "F1-Score"),
            ("96.70%", "Precision"),
            ("98.74%", "Recall"),
            ("16 Classes", "ADL Beverages"),
            ("44.9 FPS", "GPU Bench"),
        ]:
            box = tk.Frame(m_strip, bg=BG_CARD, padx=18, pady=10)
            box.pack(side="left", padx=2)
            tk.Label(box, text=val, bg=BG_CARD, fg=TEXT_DARK, font=("Consolas", 14, "bold")).pack()
            tk.Label(box, text=lbl, bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8, "bold")).pack()

        # 3 Launch Cards
        cards = tk.Frame(center, bg=BG_MAIN)
        cards.pack(pady=(4, 18))

        card_specs = [
            (
                "📷  Image / Screenshot",
                "Upload any JPG, PNG, WebP or screenshot.\nAuto-annotates 16 classes, 3D (X, Y, Z),\nand saves PNG automatically.",
                "OPEN IMAGE STUDIO  →",
                lambda: self._open_studio("image", auto_browse=False),
                YELLOW_ACC,
            ),
            (
                "🎬  Video Detection",
                "Upload MP4, AVI, MOV, MKV or WebM.\nLive HUD, frame-skip acceleration,\nfullscreen view & auto-saved MP4.",
                "OPEN VIDEO STUDIO  →",
                lambda: self._open_studio("video", auto_browse=False),
                YELLOW_HDR,
            ),
            (
                "📹  Live Webcam",
                "Real-time camera stream detection with\nproximity ranking, 3D coordinates,\nfull-screen mode & snapshot export.",
                "OPEN WEBCAM STUDIO  →",
                lambda: self._open_studio("webcam", auto_browse=False),
                BG_CARD,
            ),
        ]
        for title, desc, cta, cmd, cbg in card_specs:
            card = tk.Frame(cards, bg=BG_CARD, width=290, height=200, highlightthickness=2, highlightbackground="#171300", padx=18, pady=16)
            card.pack(side="left", padx=12)
            card.pack_propagate(False)
            tk.Label(card, text=title, bg=BG_CARD, fg=TEXT_DARK, font=("Segoe UI", 13, "bold"), anchor="w").pack(fill="x")
            tk.Label(card, text=desc, bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 9), justify="left", anchor="w").pack(fill="x", pady=(10, 14))
            self._btn(card, cta, cmd, bg=cbg, fg=TEXT_DARK, pady=9).pack(fill="x", side="bottom")

        # Utility Links
        util = tk.Frame(center, bg=BG_MAIN)
        util.pack(pady=(6, 0))
        self._btn(util, "📂  Open Outputs Folder", lambda: reveal_in_explorer(self.output_dir.get()), bg=BG_SIDE, padx=16, pady=7).pack(side="left", padx=6)
        self._btn(util, "ℹ  About System", self._show_about, bg=BG_SIDE, padx=16, pady=7).pack(side="left", padx=6)

        # Bottom Footer
        ftr = tk.Frame(parent, bg=BG_HEADER, height=34)
        ftr.pack(side="bottom", fill="x")
        ftr.pack_propagate(False)
        tk.Label(
            ftr,
            text=f"Production Build v2.0  ·  Default Output: {os.path.normpath(DEFAULT_OUTPUT_DIR)}  ·  Press F11 inside Studio for Full Screen",
            bg=BG_HEADER,
            fg="#fde68a",
            font=("Consolas", 8),
            padx=16,
        ).pack(side="left", pady=8)

    def _show_about(self):
        messagebox.showinfo(
            "About YOLOv8 · DSR Studio v2.0",
            "YOLOv8 · DSR Studio — Production Desktop Edition\n\n"
            "Project: Real-Time Object Detection with Improved YOLOv8\n"
            "         for Domestic Service Robots (BSCS FYP 2026)\n"
            "Author : Mubbara Hussain (NCBA&E Sub-Campus Rahim Yar Khan)\n"
            "Advisor: Prof. Dr. Muhammad Usman\n\n"
            f"Weights: {self.model_path.get()}\n"
            f"Outputs: {self.output_dir.get()}\n"
            "License: MIT (Code) · Dataset CC BY 4.0 (Roboflow rosd/final_hr v1)",
        )

    # ── STUDIO VIEW ──────────────────────────────────────────────────────────
    def _build_studio_view(self, parent):
        # Top Header Banner
        hdr = tk.Frame(parent, bg=BG_HEADER, height=58)
        hdr.pack(side="top", fill="x")
        hdr.pack_propagate(False)

        left_h = tk.Frame(hdr, bg=BG_HEADER)
        left_h.pack(side="left", padx=12, pady=10)
        if self._logo_hdr is not None:
            tk.Label(left_h, image=self._logo_hdr, bg=BG_HEADER).pack(side="left", padx=(0, 10))
        tk.Label(
            left_h,
            text="YOLOV8 · DSR STUDIO",
            bg=BG_HEADER,
            fg=YELLOW_ACC,
            font=("Segoe UI", 14, "bold"),
        ).pack(side="left")

        right_h = tk.Frame(hdr, bg=BG_HEADER)
        right_h.pack(side="right", padx=14, pady=10)
        self._btn(right_h, "⛶  Full Screen (F11)", self._toggle_fullscreen, bg=YELLOW_ACC, fg=TEXT_DARK, font=("Segoe UI", 9, "bold"), padx=12, pady=5).pack(side="left", padx=(0, 8))
        self._btn(right_h, "←  Home", self._show_home, bg="#2f2706", fg=YELLOW_ACC, active="#4a3f0e", font=("Segoe UI", 9, "bold"), padx=12, pady=5).pack(side="left")

        # Bottom Status Bar (packed BEFORE body so it is ALWAYS visible!)
        btm = tk.Frame(parent, bg=YELLOW_HDR, height=34, highlightthickness=1, highlightbackground=BORDER)
        btm.pack(side="bottom", fill="x")
        btm.pack_propagate(False)
        tk.Label(btm, textvariable=self.status_var, bg=YELLOW_HDR, fg=TEXT_DARK, font=("Segoe UI", 9, "bold"), padx=12).pack(side="left", pady=6)
        tk.Label(btm, textvariable=self.metrics_var, bg=YELLOW_HDR, fg=TEXT_DARK, font=("Consolas", 9, "bold"), padx=12).pack(side="right", pady=6)

        # Body Split: Scrollable Left Panel | Center Preview | Wider 5-Col Right Panel
        body = tk.Frame(parent, bg=BG_MAIN)
        body.pack(side="top", fill="both", expand=True, padx=10, pady=10)

        # Scrollable Left Sidebar
        left_wrap = tk.Frame(body, bg=BG_SIDE, width=326, highlightthickness=1, highlightbackground=BORDER)
        left_wrap.pack(side="left", fill="y", padx=(0, 10))
        left_wrap.pack_propagate(False)

        left_canvas = tk.Canvas(left_wrap, bg=BG_SIDE, highlightthickness=0, bd=0)
        left_scroll = ttk.Scrollbar(left_wrap, orient="vertical", command=left_canvas.yview)
        left_inner = tk.Frame(left_canvas, bg=BG_SIDE)
        left_inner.bind("<Configure>", lambda _e: left_canvas.configure(scrollregion=left_canvas.bbox("all")))
        left_canvas.create_window((0, 0), window=left_inner, anchor="nw", width=306)
        left_canvas.configure(yscrollcommand=left_scroll.set)
        left_canvas.pack(side="left", fill="both", expand=True)
        left_scroll.pack(side="right", fill="y")

        # Smooth mousewheel scroll over left panel
        def _on_wheel(ev):
            left_canvas.yview_scroll(int(-1 * (ev.delta / 120)), "units")
        left_canvas.bind("<Enter>", lambda _e: left_canvas.bind_all("<MouseWheel>", _on_wheel))
        left_canvas.bind("<Leave>", lambda _e: left_canvas.unbind_all("<MouseWheel>"))

        center = tk.Frame(body, bg=BG_MAIN)
        center.pack(side="left", fill="both", expand=True, padx=(0, 10))

        right = tk.Frame(body, bg=BG_CARD, width=352, highlightthickness=1, highlightbackground=BORDER)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        self._build_left_panel(left_inner)
        self._build_center_panel(center)
        self._build_right_panel(right)

    def _card(self, parent, title: str):
        frame = tk.Frame(parent, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER, padx=10, pady=8)
        frame.pack(fill="x", padx=10, pady=(8, 0))
        tk.Label(frame, text=title, bg=BG_CARD, fg=TEXT_DIM, font=("Consolas", 8, "bold"), anchor="w").pack(fill="x", pady=(0, 5))
        return frame

    def _build_left_panel(self, parent):
        # 1. Input Source
        c_src = self._card(parent, "1. INPUT SOURCE")
        self._btn(c_src, "📷  Upload Screenshot / Image", self._upload_image, bg=YELLOW_ACC, pady=6).pack(fill="x", pady=2)
        self._btn(c_src, "🎬  Upload Video (.mp4 / .avi / ...)", self._upload_video, bg=YELLOW_HDR, pady=6).pack(fill="x", pady=2)
        self._btn(c_src, "📹  Live Webcam (Preview & Run)", self._select_webcam, bg="#fef9c3", pady=6).pack(fill="x", pady=2)

        cam_bar = tk.Frame(c_src, bg=BG_CARD)
        cam_bar.pack(fill="x", pady=(4, 1))
        tk.Label(cam_bar, text="Cam:", bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8, "bold")).pack(side="left")
        self.cam_combo = ttk.Combobox(cam_bar, textvariable=self.cam_index_var, values=("0", "1", "2", "3"), width=3, state="readonly", font=("Consolas", 8, "bold"))
        self.cam_combo.pack(side="left", padx=(3, 4))
        self.cam_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_cam_setting_changed())
        self.cam_res_combo = ttk.Combobox(cam_bar, textvariable=self.cam_res_var, values=tuple(WEBCAM_RESOLUTIONS.keys()), width=13, state="readonly", font=("Segoe UI", 8))
        self.cam_res_combo.pack(side="left", padx=(0, 4))
        self.cam_res_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_cam_setting_changed())
        self.btn_scan_cam = self._btn(cam_bar, "🔍", self._scan_cameras, bg="#fef9c3", font=("Segoe UI", 8, "bold"), padx=6, pady=2)
        self.btn_scan_cam.pack(side="right")

        self.file_lbl = tk.Label(c_src, text="No file selected", bg=BG_CARD, fg=TEXT_DIM, font=("Consolas", 8), anchor="w", wraplength=260, justify="left")
        self.file_lbl.pack(fill="x", pady=(4, 0))

        # 2. Model Weights
        c_mod = self._card(parent, "2. MODEL WEIGHTS")
        self.model_lbl = tk.Label(c_mod, text=os.path.basename(self.model_path.get()), bg=BG_CARD, fg=TEXT_DARK, font=("Consolas", 9, "bold"), anchor="w", wraplength=260, justify="left")
        self.model_lbl.pack(fill="x")
        self._btn(c_mod, "Browse Model (.pt / .onnx)", self._browse_model, bg="#fef9c3", font=("Segoe UI", 8, "bold"), pady=4).pack(fill="x", pady=(4, 0))

        # 3. Settings
        c_set = self._card(parent, "3. DETECTION SETTINGS")
        conf_row = tk.Frame(c_set, bg=BG_CARD)
        conf_row.pack(fill="x")
        tk.Label(conf_row, text="Confidence Threshold", bg=BG_CARD, fg=TEXT_DARK, font=("Segoe UI", 9)).pack(side="left")
        self.conf_val_lbl = tk.Label(conf_row, text=f"{self.conf_var.get():.2f}", bg=BG_CARD, fg="#92400e", font=("Consolas", 9, "bold"))
        self.conf_val_lbl.pack(side="right")

        tk.Scale(
            c_set,
            from_=0.10,
            to=0.90,
            resolution=0.05,
            orient="horizontal",
            variable=self.conf_var,
            command=lambda _v: self.conf_val_lbl.config(text=f"{self.conf_var.get():.2f}"),
            bg=BG_CARD,
            fg=TEXT_DARK,
            troughcolor="#e8cf62",
            activebackground=YELLOW_ACC,
            highlightthickness=0,
            showvalue=False,
        ).pack(fill="x", pady=(0, 4))

        skip_row = tk.Frame(c_set, bg=BG_CARD)
        skip_row.pack(fill="x", pady=(0, 4))
        tk.Label(skip_row, text="Video Frame Skip", bg=BG_CARD, fg=TEXT_DARK, font=("Segoe UI", 9)).pack(side="left")
        tk.Spinbox(skip_row, from_=1, to=10, width=4, textvariable=self.skip_var, font=("Consolas", 9, "bold"), justify="center", bg="#fff", fg=TEXT_DARK).pack(side="right")

        tk.Checkbutton(c_set, text="Full HUD overlay (sidebar + bars)", variable=self.show_hud_var, bg=BG_CARD, fg=TEXT_DARK, activebackground=BG_CARD, selectcolor=YELLOW_HDR, font=("Segoe UI", 9)).pack(anchor="w")
        tk.Checkbutton(c_set, text="Auto-save output after run", variable=self.auto_save_var, bg=BG_CARD, fg=TEXT_DARK, activebackground=BG_CARD, selectcolor=YELLOW_HDR, font=("Segoe UI", 9)).pack(anchor="w")

        # 4. Run Controls
        c_run = self._card(parent, "4. RUN & PLAYBACK")
        self.btn_run = self._btn(c_run, "▶  RUN DETECTION", self._start_run, bg=BG_HEADER, fg=YELLOW_ACC, active="#2f2706", font=("Segoe UI", 10, "bold"), pady=9)
        self.btn_run.pack(fill="x", pady=(0, 5))

        ctrl_row = tk.Frame(c_run, bg=BG_CARD)
        ctrl_row.pack(fill="x")
        self.btn_pause = self._btn(ctrl_row, "⏸ Pause", self._toggle_pause, bg=YELLOW_HDR, state="disabled", pady=5)
        self.btn_pause.pack(side="left", fill="x", expand=True, padx=(0, 3))
        self.btn_stop = self._btn(ctrl_row, "■ Stop", self._stop_run, bg=RED_STOP, fg="#fff", active="#991b1b", state="disabled", pady=5)
        self.btn_stop.pack(side="right", fill="x", expand=True, padx=(3, 0))

        self.progress = ttk.Progressbar(c_run, orient="horizontal", mode="determinate", maximum=100)
        self.progress.pack(fill="x", pady=(8, 2))

        # 5. Export & Save Destination (always clearly displayed!)
        c_out = self._card(parent, "5. EXPORT & SAVE LOCATION")
        tk.Label(c_out, text="Files will be saved to:", bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8, "bold"), anchor="w").pack(fill="x")
        self.out_dir_lbl = tk.Label(
            c_out,
            text=os.path.normpath(self.output_dir.get()),
            bg="#fef9c3",
            fg=TEXT_DARK,
            font=("Consolas", 8),
            anchor="w",
            wraplength=256,
            justify="left",
            padx=6,
            pady=4,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        self.out_dir_lbl.pack(fill="x", pady=(3, 5))

        self._btn(c_out, "📁  Change Save Folder…", self._choose_output_dir, bg="#fef9c3", font=("Segoe UI", 8, "bold"), pady=4).pack(fill="x", pady=2)
        self.btn_save = self._btn(c_out, "💾  Save Snapshot PNG As…", self._save_snapshot, bg=YELLOW_HDR, state="disabled", font=("Segoe UI", 8, "bold"), pady=5)
        self.btn_save.pack(fill="x", pady=2)

        exp_row = tk.Frame(c_out, bg=BG_CARD)
        exp_row.pack(fill="x", pady=(2, 0))
        self._btn(exp_row, "📂 Open Folder", lambda: reveal_in_explorer(self._last_saved_path or self.output_dir.get()), bg="#fef9c3", font=("Segoe UI", 8, "bold"), pady=4).pack(side="left", fill="x", expand=True, padx=(0, 3))
        self.btn_open_last = self._btn(exp_row, "↗ Open Last", self._open_last_saved, bg="#fef9c3", state="disabled", font=("Segoe UI", 8, "bold"), pady=4)
        self.btn_open_last.pack(side="right", fill="x", expand=True, padx=(3, 0))

        self.last_saved_lbl = tk.Label(c_out, textvariable=self.last_saved_var, bg=BG_CARD, fg=GREEN_OK, font=("Consolas", 8), anchor="w", wraplength=260, justify="left")
        self.last_saved_lbl.pack(fill="x", pady=(6, 2))

        tk.Frame(parent, bg=BG_SIDE, height=12).pack()

    def _build_center_panel(self, parent):
        top = tk.Frame(parent, bg=BG_MAIN)
        top.pack(fill="x", pady=(0, 6))
        self.mode_badge = tk.Label(
            top,
            text="MODE: IMAGE / SCREENSHOT",
            bg=YELLOW_ACC,
            fg=TEXT_DARK,
            font=("Consolas", 9, "bold"),
            padx=10,
            pady=4,
            highlightthickness=1,
            highlightbackground="#171300",
        )
        self.mode_badge.pack(side="left")

        self._btn(top, "⛶  Full Screen", self._toggle_fullscreen, bg=BG_HEADER, fg=YELLOW_ACC, active="#2f2706", font=("Segoe UI", 8, "bold"), padx=10, pady=4).pack(side="right")

        tk.Label(
            top,
            text="Double-click video screen or press F11 for Full Screen",
            bg=BG_MAIN,
            fg=TEXT_DIM,
            font=("Segoe UI", 8),
            padx=10,
        ).pack(side="right")

        wrap = tk.Frame(parent, bg=BG_PREVIEW, highlightthickness=2, highlightbackground="#171300")
        wrap.pack(fill="both", expand=True)
        wrap.bind("<Configure>", self._on_preview_resize)

        self.preview_lbl = tk.Label(
            wrap,
            text="Upload a Screenshot / Image, Video, or click Live Webcam\nfrom the left panel, then click  ▶ RUN DETECTION",
            bg=BG_PREVIEW,
            fg=YELLOW_ACC,
            font=("Segoe UI", 13, "bold"),
            justify="center",
            cursor="hand2",
        )
        self.preview_lbl.pack(fill="both", expand=True)
        self.preview_lbl.bind("<Double-Button-1>", lambda _e: self._toggle_fullscreen())

    def _build_right_panel(self, parent):
        hdr = tk.Frame(parent, bg=YELLOW_HDR, padx=10, pady=8, highlightthickness=1, highlightbackground=BORDER)
        hdr.pack(fill="x")
        tk.Label(hdr, text="PROXIMITY RANKING", bg=YELLOW_HDR, fg=TEXT_DARK, font=("Consolas", 10, "bold")).pack(side="left")
        self.obj_count_lbl = tk.Label(hdr, text="0 objects", bg=YELLOW_HDR, fg=TEXT_DIM, font=("Consolas", 9))
        self.obj_count_lbl.pack(side="right")

        # 5 well-proportioned columns — zero clipping!
        cols = ("rank", "class", "conf", "depth", "zone")
        self.tree = ttk.Treeview(parent, columns=cols, show="headings", style="Yellow.Treeview")
        for c, w, title, anch in [
            ("rank", 30, "#", "center"),
            ("class", 106, "Class", "w"),
            ("conf", 46, "Conf", "center"),
            ("depth", 56, "Dist", "center"),
            ("zone", 88, "Zone", "center"),
        ]:
            self.tree.heading(c, text=title)
            self.tree.column(c, width=w, minwidth=w, anchor=anch, stretch=(c == "class"))
        self.tree.pack(fill="both", expand=True, padx=4, pady=4)

        coords_box = tk.Frame(parent, bg=BG_SIDE, padx=10, pady=10, highlightthickness=1, highlightbackground=BORDER)
        coords_box.pack(fill="x", side="bottom")
        tk.Label(coords_box, text="NEAREST OBJECT (3D CAMERA COORDS)", bg=BG_SIDE, fg=TEXT_DIM, font=("Consolas", 8, "bold")).pack(anchor="w")
        self.nearest_lbl = tk.Label(
            coords_box,
            text="No detections yet",
            bg=BG_SIDE,
            fg=TEXT_DARK,
            font=("Consolas", 9, "bold"),
            justify="left",
            wraplength=324,
        )
        self.nearest_lbl.pack(anchor="w", pady=(4, 0))

    # ── FULL-SCREEN DETECTION WINDOW ─────────────────────────────────────────
    def _toggle_fullscreen(self):
        if self._fs_win is not None and self._fs_win.winfo_exists():
            self._exit_fullscreen()
            return
        win = tk.Toplevel(self.root)
        win.title("YOLOv8 · DSR — Full-Screen Detection")
        win.configure(bg=BG_PREVIEW)
        win.attributes("-fullscreen", True)
        win.bind("<Escape>", lambda _e: self._exit_fullscreen())
        win.bind("<F11>", lambda _e: self._exit_fullscreen())
        win.bind("<space>", lambda _e: self._toggle_pause())
        win.protocol("WM_DELETE_WINDOW", self._exit_fullscreen)

        lbl = tk.Label(win, bg=BG_PREVIEW, text="No frame loaded yet — start detection to view live feed", fg=YELLOW_ACC, font=("Segoe UI", 16, "bold"))
        lbl.pack(fill="both", expand=True)

        bar = tk.Frame(win, bg=BG_HEADER, height=54, highlightthickness=1, highlightbackground=YELLOW_ACC)
        bar.pack(side="bottom", fill="x")
        bar.pack_propagate(False)

        info_lbl = tk.Label(bar, textvariable=self.metrics_var, bg=BG_HEADER, fg="#fde68a", font=("Consolas", 10, "bold"), padx=18)
        info_lbl.pack(side="left")

        btns = tk.Frame(bar, bg=BG_HEADER)
        btns.pack(side="right", padx=14, pady=8)
        pause_btn = self._btn(btns, "⏸ Pause" if not self._pause_event.is_set() else "▶ Resume", self._toggle_pause, bg=YELLOW_HDR, state="normal" if self._running else "disabled", pady=4)
        pause_btn.pack(side="left", padx=4)
        self._btn(btns, "💾 Snapshot", self._save_snapshot, bg="#fef9c3", state="normal" if self._last_annotated is not None else "disabled", pady=4).pack(side="left", padx=4)
        self._btn(btns, "■ Stop", self._stop_run, bg=RED_STOP, fg="#fff", active="#991b1b", state="normal" if self._running else "disabled", pady=4).pack(side="left", padx=4)
        self._btn(btns, "✕ Exit Full Screen (Esc)", self._exit_fullscreen, bg=YELLOW_ACC, fg=TEXT_DARK, pady=4).pack(side="left", padx=(10, 0))

        self._fs_win = win
        self._fs_lbl = lbl
        self._fs_info = info_lbl
        self._fs_pause_btn = pause_btn

        if self._last_annotated is not None:
            win.update_idletasks()
            self._render_to_fullscreen(self._last_annotated)

    def _exit_fullscreen(self):
        if self._fs_win is not None and self._fs_win.winfo_exists():
            self._fs_win.destroy()
        self._fs_win = None
        self._fs_lbl = None
        self._fs_info = None
        self._fs_pause_btn = None

    def _on_escape(self, _e):
        if self._fs_win is not None and self._fs_win.winfo_exists():
            self._exit_fullscreen()

    def _render_to_fullscreen(self, bgr):
        if self._fs_win is None or not self._fs_win.winfo_exists() or self._fs_lbl is None:
            return
        pw = max(200, self._fs_win.winfo_width() - 8)
        ph = max(200, self._fs_win.winfo_height() - 62)
        h, w = bgr.shape[:2]
        scale = min(pw / w, ph / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if nw != w or nh != h:
            rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        tk_img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._tk_fs_img = tk_img
        self._fs_lbl.config(image=tk_img, text="")

    # ── Completion Dialog (Shows Exact Path + Quick Actions) ─────────────────
    def _show_export_dialog(self, saved_path: str, summary: str):
        dlg = tk.Toplevel(self.root)
        dlg.title("Export Saved Successfully")
        dlg.configure(bg=BG_MAIN)
        dlg.resizable(False, False)
        dlg.transient(self.root)
        dlg.grab_set()

        tk.Frame(dlg, bg=BG_HEADER, height=6).pack(fill="x")
        body = tk.Frame(dlg, bg=BG_MAIN, padx=22, pady=18)
        body.pack(fill="both", expand=True)

        tk.Label(body, text="✅  Detection Complete & File Saved", bg=BG_MAIN, fg=GREEN_OK, font=("Segoe UI", 13, "bold")).pack(anchor="w")
        tk.Label(body, text=summary, bg=BG_MAIN, fg=TEXT_DARK, font=("Segoe UI", 9)).pack(anchor="w", pady=(6, 10))

        path_box = tk.Frame(body, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER, padx=10, pady=8)
        path_box.pack(fill="x")
        tk.Label(path_box, text="SAVED FILE PATH", bg=BG_CARD, fg=TEXT_DIM, font=("Consolas", 8, "bold")).pack(anchor="w")
        tk.Label(path_box, text=os.path.normpath(saved_path), bg=BG_CARD, fg=TEXT_DARK, font=("Consolas", 9, "bold"), wraplength=460, justify="left").pack(anchor="w", pady=(2, 2))
        tk.Label(path_box, text=f"Size: {human_size(saved_path)}", bg=BG_CARD, fg=TEXT_DIM, font=("Consolas", 8)).pack(anchor="w")

        row = tk.Frame(body, bg=BG_MAIN)
        row.pack(fill="x", pady=(16, 0))
        self._btn(row, "▶ Open File", lambda: (open_file_default(saved_path), dlg.destroy()), bg=BG_HEADER, fg=YELLOW_ACC, active="#2f2706", pady=7).pack(side="left", padx=(0, 6))
        self._btn(row, "📂 Show in Folder", lambda: (reveal_in_explorer(saved_path), dlg.destroy()), bg=YELLOW_ACC, fg=TEXT_DARK, pady=7).pack(side="left", padx=6)
        self._btn(row, "💾 Save Copy As…", lambda: self._save_copy_as(saved_path, dlg), bg=YELLOW_HDR, fg=TEXT_DARK, pady=7).pack(side="left", padx=6)
        self._btn(row, "Close", dlg.destroy, bg=BG_CARD, fg=TEXT_DARK, pady=7).pack(side="right")

        dlg.update_idletasks()
        x = self.root.winfo_x() + (self.root.winfo_width() - dlg.winfo_width()) // 2
        y = self.root.winfo_y() + (self.root.winfo_height() - dlg.winfo_height()) // 2
        dlg.geometry(f"+{max(20, x)}+{max(20, y)}")

    def _save_copy_as(self, src_path: str, parent_dlg=None):
        ext = os.path.splitext(src_path)[1].lower()
        ftypes = [("PNG Image", "*.png"), ("JPEG Image", "*.jpg")] if ext in (".png", ".jpg", ".jpeg") else [("MP4 Video", "*.mp4")]
        dst = filedialog.asksaveasfilename(title="Save Copy As", initialfile=os.path.basename(src_path), defaultextension=ext or ".png", filetypes=ftypes)
        if dst:
            shutil.copy2(src_path, dst)
            self.status_var.set(f"Saved copy: {dst}")
            if parent_dlg:
                parent_dlg.destroy()

    # ── Callbacks ────────────────────────────────────────────────────────────
    def _on_preview_resize(self, event):
        if event.width > 50 and event.height > 50:
            self._preview_size = (event.width - 8, event.height - 8)

    def _choose_output_dir(self):
        chosen = filedialog.askdirectory(title="Choose Folder for Saved Images & Videos", initialdir=self.output_dir.get())
        if not chosen:
            return
        os.makedirs(chosen, exist_ok=True)
        self.output_dir.set(chosen)
        self.out_dir_lbl.config(text=os.path.normpath(chosen))
        self.status_var.set(f"Output folder set to: {os.path.normpath(chosen)}")

    def _open_last_saved(self):
        if self._last_saved_path and os.path.exists(self._last_saved_path):
            open_file_default(self._last_saved_path)

    def _record_saved(self, path: str, summary: str, show_dialog: bool = True):
        self._last_saved_path = path
        self.last_saved_var.set(f"Last saved: {os.path.basename(path)} ({human_size(path)})")
        self.btn_open_last.config(state="normal")
        if show_dialog:
            self._show_export_dialog(path, summary)

    def _upload_image(self):
        path = filedialog.askopenfilename(title="Select Screenshot or Image", filetypes=IMAGE_TYPES)
        if not path:
            return
        self._cam_preview_token += 1
        self._stop_run()
        self.mode.set("image")
        self.media_path.set(path)
        self.mode_badge.config(text="MODE: IMAGE / SCREENSHOT")
        self.file_lbl.config(text=path)
        img = imread_unicode(path)
        if img is None:
            messagebox.showerror("Invalid Image", f"Could not read image:\n{path}")
            return
        self._last_annotated = img
        self._display_bgr(img)
        self.btn_save.config(state="normal")
        self.progress["value"] = 0
        self.status_var.set(f"Loaded {os.path.basename(path)} ({img.shape[1]}×{img.shape[0]}) — click ▶ RUN DETECTION.")

    def _upload_video(self):
        path = filedialog.askopenfilename(title="Select Video File", filetypes=VIDEO_TYPES)
        if not path:
            return
        self._cam_preview_token += 1
        self._stop_run()
        self.mode.set("video")
        self.media_path.set(path)
        self.mode_badge.config(text="MODE: VIDEO PLAYBACK")
        self.file_lbl.config(text=path)
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            messagebox.showerror("Invalid Video", f"Could not open video:\n{path}")
            return
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ret, frame = cap.read()
        cap.release()
        if ret:
            self._last_annotated = frame
            self._display_bgr(frame)
            self.btn_save.config(state="normal")
        self.progress["value"] = 0
        self.status_var.set(f"Loaded {os.path.basename(path)} ({w}×{h} @ {fps:.1f} FPS, {tot} frames) — click ▶ RUN DETECTION.")

    def _get_cam_params(self):
        try:
            idx = int(self.cam_index_var.get())
        except (ValueError, TypeError):
            idx = 0
            self.cam_index_var.set("0")
        rw, rh = WEBCAM_RESOLUTIONS.get(self.cam_res_var.get(), (640, 480))
        return idx, rw, rh

    def _on_cam_setting_changed(self):
        if self.mode.get() == "webcam" and not self._running:
            self._select_webcam()

    def _select_webcam(self):
        self._stop_run()
        idx, rw, rh = self._get_cam_params()
        self.mode.set("webcam")
        self.media_path.set(str(idx))
        self.mode_badge.config(text=f"MODE: LIVE WEBCAM (CAM {idx})")
        self.file_lbl.config(text=f"Webcam #{idx} ({rw}×{rh}) — checking camera…")
        self.progress["value"] = 0
        self.status_var.set(f"Checking Webcam #{idx}…")
        self._preview_webcam_async(idx, rw, rh)

    def _preview_webcam_async(self, idx: int, rw: int, rh: int):
        self._cam_preview_token += 1
        token = self._cam_preview_token
        self.preview_lbl.config(
            image="",
            text=f"Opening Webcam #{idx} preview…\n(Testing Windows MSMF / DirectShow backends)",
            fg=YELLOW_ACC,
        )

        def _work():
            # Wait briefly if a running stream is currently releasing the camera
            if self._worker is not None and self._worker.is_alive():
                self._worker.join(timeout=2.0)
            if token != self._cam_preview_token or self._running:
                return
            with self._cam_lock:
                cap, frame, bname, err = open_webcam(idx, rw, rh, retries=10)
                if cap is not None:
                    cap.release()
            if token != self._cam_preview_token or self._running:
                return

            def _ui():
                if frame is not None:
                    fh, fw = frame.shape[:2]
                    self._cam_backend_name = bname
                    self._last_annotated = frame
                    self._display_bgr(frame)
                    self.btn_save.config(state="normal")
                    self.file_lbl.config(text=f"Webcam #{idx} · {fw}×{fh} · {bname} (Ready)")
                    self.status_var.set(f"Webcam #{idx} ready ({fw}×{fh} via {bname}) — click ▶ RUN DETECTION for live AI.")
                else:
                    self._tk_img = None
                    self.preview_lbl.config(
                        image="",
                        text=f"Webcam #{idx} unavailable\nClick '🔍' to scan cameras or close other camera apps.",
                        fg="#fca5a5",
                    )
                    self.file_lbl.config(text=f"Webcam #{idx} unavailable — see error log")
                    self.status_var.set(f"Webcam #{idx} could not be opened — click '🔍' or try another index.")

            self.root.after(0, _ui)

        threading.Thread(target=_work, daemon=True).start()

    def _scan_cameras(self):
        if self._running:
            messagebox.showinfo("Stop First", "Stop the active detection stream before scanning cameras.")
            return
        self.btn_scan_cam.config(state="disabled")
        self.status_var.set("Scanning cameras (indices 0–3)…")

        def _work():
            with self._cam_lock:
                found = probe_cameras(max_index=4)

            def _ui():
                self.btn_scan_cam.config(state="normal")
                if not found:
                    self.status_var.set("No working webcam detected (indices 0–3).")
                    messagebox.showwarning(
                        "No Camera Found",
                        "No working webcam was detected on indices 0–3.\n\n"
                        "• Check USB cable / laptop camera privacy shutter.\n"
                        "• Close Zoom, Teams, Chrome, or Camera app if open.\n"
                        "• Check Windows Settings → Privacy & security → Camera.",
                    )
                    return
                vals = sorted(set([str(item[0]) for item in found] + ["0", "1", "2", "3"]))
                self.cam_combo.config(values=tuple(vals))
                idx0, b0, fw0, fh0 = found[0]
                self.cam_index_var.set(str(idx0))
                summary = "\n".join(f"  • Cam #{i}: {w}×{h} ({b})" for i, b, w, h in found)
                log_event(f"[WEBCAM] Scan found: {found}")
                self.status_var.set(f"Found {len(found)} camera(s): {', '.join(f'Cam {i} ({b})' for i, b, _, _ in found)}")
                messagebox.showinfo("Cameras Detected", f"Working camera(s) found:\n\n{summary}\n\nSelected Cam #{idx0}.")
                self._select_webcam()

            self.root.after(0, _ui)

        threading.Thread(target=_work, daemon=True).start()

    def _browse_model(self):
        path = filedialog.askopenfilename(title="Select YOLO Weights (.pt / .onnx)", filetypes=MODEL_TYPES)
        if not path:
            return
        self.model_path.set(path)
        self.model_lbl.config(text=os.path.basename(path))
        self.model = None
        self.loaded_model_path = None
        self.status_var.set(f"Selected weights: {os.path.basename(path)} (loads on next RUN).")

    def _ensure_model(self):
        mp = self.model_path.get()
        if not os.path.exists(mp):
            raise FileNotFoundError(f"Model weights not found:\n{mp}")
        if self.model is None or self.loaded_model_path != mp:
            self._set_status(f"Loading model {os.path.basename(mp)}...")
            self.model = YOLO(mp)
            self.class_map = core.build_class_map_from_model(self.model)
            self.loaded_model_path = mp
            if not self.class_map:
                raise RuntimeError("Loaded model has no class names.")

    def _start_run(self):
        # If previous worker is still stopping, queue launch cleanly instead of ignoring click!
        if self._running or (self._worker is not None and self._worker.is_alive()):
            if self._stop_event.is_set():
                if not self._pending_start:
                    self._pending_start = True
                    self.status_var.set("Waiting for previous stream to close, then starting…")
                self.root.after(80, self._start_run)
            return
        self._pending_start = False

        mode = self.mode.get()
        if mode in ("image", "video") and not self.media_path.get():
            messagebox.showinfo("Select Input First", "Please upload a screenshot/image or a video (or choose Live Webcam) first.")
            return
        if not os.path.exists(self.model_path.get()):
            messagebox.showerror("Model Missing", f"Model weights not found:\n{self.model_path.get()}")
            return

        # Cancel any pending webcam still-preview so it cannot collide with stream start
        self._cam_preview_token += 1
        self._stop_event.clear()
        self._pause_event.clear()
        self._running = True
        self._run_id += 1
        run_id = self._run_id
        self.btn_run.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.btn_pause.config(state="normal" if mode in ("video", "webcam") else "disabled", text="⏸ Pause")

        target = self._run_image if mode == "image" else self._run_stream
        self._worker = threading.Thread(target=target, args=(run_id,), daemon=True)
        self._worker.start()

    def _toggle_pause(self):
        if not self._running:
            return
        if self._pause_event.is_set():
            self._pause_event.clear()
            self.btn_pause.config(text="⏸ Pause")
            if self._fs_pause_btn and self._fs_pause_btn.winfo_exists():
                self._fs_pause_btn.config(text="⏸ Pause")
            self.status_var.set("Resumed.")
        else:
            self._pause_event.set()
            self.btn_pause.config(text="▶ Resume")
            if self._fs_pause_btn and self._fs_pause_btn.winfo_exists():
                self._fs_pause_btn.config(text="▶ Resume")
            self.status_var.set("Paused — click Resume to continue.")

    def _stop_run(self):
        self._pending_start = False
        if self._running or (self._worker is not None and self._worker.is_alive()):
            self._stop_event.set()
            self._pause_event.clear()
            self.status_var.set("Stopping...")

    def _finish_run(self, run_id: int, msg: str, saved_path: str = None, summary: str = "", error_title: str = None, error_detail: str = None):
        def _ui():
            if run_id != self._run_id:
                return
            self._running = False
            self.btn_run.config(state="normal")
            self.btn_stop.config(state="disabled")
            self.btn_pause.config(state="disabled", text="⏸ Pause")
            self.status_var.set(msg)
            if error_detail:
                messagebox.showerror(error_title or "Detection Error", error_detail)
            elif saved_path and os.path.exists(saved_path) and os.path.getsize(saved_path) > 0:
                self._record_saved(saved_path, summary or msg, show_dialog=True)
        self.root.after(0, _ui)

    # ── UI Render Helpers (Main Thread Only) ─────────────────────────────────
    def _set_status(self, msg: str):
        self.root.after(0, lambda: self.status_var.set(msg))

    def _display_bgr(self, bgr):
        pw, ph = self._preview_size
        h, w = bgr.shape[:2]
        scale = min(max(1, pw) / w, max(1, ph) / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if nw != w or nh != h:
            rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        tk_img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._tk_img = tk_img
        self.preview_lbl.config(image=tk_img, text="")
        # Also mirror live feed to full-screen window if active
        if self._fs_win is not None and self._fs_win.winfo_exists():
            self._render_to_fullscreen(bgr)

    def _update_table(self, results, fps: float, frame_txt: str):
        for item in self.tree.get_children():
            self.tree.delete(item)
        for i, res in enumerate(results):
            det = res["det"]
            depth = res["pose"]["depth"]
            plabel, _ = core.prox_info(depth)
            self.tree.insert("", "end", values=(i + 1, det["class"], f"{det['det_conf']*100:.0f}%", f"{depth:.2f}m", plabel))
        n = len(results)
        self.obj_count_lbl.config(text=f"{n} object{'s' if n != 1 else ''}")
        if n:
            top = results[0]
            pos = top["pose"]["position"]
            plabel, _ = core.prox_info(top["pose"]["depth"])
            self.nearest_lbl.config(
                text=f"{top['det']['class'].upper()} ({top['det']['det_conf']*100:.0f}%) — {plabel}\n"
                     f"X {pos[0]:+.3f}   Y {pos[1]:+.3f}   Z {pos[2]:.3f} m"
            )
        else:
            self.nearest_lbl.config(text="No detections in frame")
        fps_str = f"{fps:.1f}" if fps > 0 else "—"
        self.metrics_var.set(f"Objects: {n}   |   FPS: {fps_str}   |   Frame: {frame_txt}")

    # ── Worker Threads ───────────────────────────────────────────────────────
    def _annotate_compact(self, frame, results, fps, frame_idx, tot_frames, conf, recording, label, with_bar: bool):
        """Resolution-adaptive HUD for webcam / HD frames (<1600px wide) with zero clipping."""
        out = frame.copy()
        h, w = out.shape[:2]
        scale = max(0.45, min(1.0, w / 960.0))
        thick = max(1, int(round(2 * scale)))
        arm = max(10, int(22 * scale))

        for rank, res in enumerate(results):
            det = res["det"]
            pose = res["pose"]
            cyl = res["cyl_info"]
            plabel, pc = core.prox_info(pose["depth"])
            x1, y1, x2, y2 = det["bbox"]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            # Thin box + crisp L-corners
            cv2.rectangle(out, (x1, y1), (x2, y2), cyl["color"], 1, cv2.LINE_AA)
            bw_arm = max(8, min(arm, (x2 - x1) // 3, (y2 - y1) // 3))
            for p1, p2 in [
                ((x1, y1), (x1 + bw_arm, y1)), ((x1, y1), (x1, y1 + bw_arm)),
                ((x2, y1), (x2 - bw_arm, y1)), ((x2, y1), (x2, y1 + bw_arm)),
                ((x1, y2), (x1 + bw_arm, y2)), ((x1, y2), (x1, y2 - bw_arm)),
                ((x2, y2), (x2 - bw_arm, y2)), ((x2, y2), (x2, y2 - bw_arm)),
            ]:
                cv2.line(out, p1, p2, cyl["color"], max(2, thick + 1), cv2.LINE_AA)

            # Compact dark label pill above box (or inside top if near edge)
            txt = f"#{rank+1} {det['class'].replace('_', ' ').upper()} {det['det_conf']*100:.0f}% | {pose['depth']:.2f}m"
            (tw, th), bl = cv2.getTextSize(txt, core.FONT, scale * 0.85, thick)
            pad_x, pad_y = max(4, int(6 * scale)), max(3, int(5 * scale))
            lx1 = max(2, min(x1, w - tw - pad_x * 2 - 2))
            ly2 = y1 - 4 if y1 - th - pad_y * 2 - 6 >= 42 else min(h - 4, y1 + th + pad_y * 2 + 6)
            ly1 = max(0, ly2 - th - pad_y * 2)
            core.filled_rect(out, (lx1, ly1), (lx1 + tw + pad_x * 2, ly2), (20, 17, 4), 0.82, 4)
            cv2.rectangle(out, (lx1, ly1), (lx1 + tw + pad_x * 2, ly2), pc, 1, cv2.LINE_AA)
            cv2.putText(out, txt, (lx1 + pad_x, ly2 - pad_y), core.FONT, scale * 0.85, pc, thick, cv2.LINE_AA)

            # 3D coords mini-pill if box has room below
            if with_bar and y2 + 22 < h:
                pos = pose["position"]
                ctxt = f"X:{pos[0]:+.2f} Y:{pos[1]:+.2f} Z:{pos[2]:.2f}m"
                (cw, ch), _ = cv2.getTextSize(ctxt, core.FONT, scale * 0.65, 1)
                cx1 = max(2, min(x1, w - cw - 10))
                cy1 = y2 + 3
                cy2 = min(h - 2, cy1 + ch + 8)
                core.filled_rect(out, (cx1, cy1), (cx1 + cw + 8, cy2), (20, 17, 4), 0.78, 3)
                cv2.putText(out, ctxt, (cx1 + 4, cy2 - 4), core.FONT, scale * 0.65, (0, 210, 255), 1, cv2.LINE_AA)

        if with_bar:
            bar_h = max(30, int(36 * scale + 10))
            core.filled_rect(out, (6, 6), (w - 6, 6 + bar_h), (23, 19, 0), 0.84, 6)
            cv2.rectangle(out, (6, 6), (w - 6, 6 + bar_h), (20, 196, 250), 1, cv2.LINE_AA)
            state_txt = "REC" if recording else "LIVE"
            state_col = (60, 60, 255) if recording else (50, 230, 120)
            mid_y = 6 + bar_h // 2 + int(6 * scale)
            left_txt = f"{state_txt}  |  {fps:.1f} FPS  |  {label}"
            right_txt = f"Obj:{len(results)}  Conf:{conf:.2f}"
            cv2.putText(out, left_txt, (16, mid_y), core.FONT, scale * 0.82, state_col, thick, cv2.LINE_AA)
            (rw, _), _ = cv2.getTextSize(right_txt, core.FONT, scale * 0.78, thick)
            cv2.putText(out, right_txt, (max(16, w - rw - 16), mid_y), core.FONT, scale * 0.78, (138, 230, 253), thick, cv2.LINE_AA)
            if not results:
                hint = f"No objects detected (conf >= {conf:.2f})"
                (hw, hh), _ = cv2.getTextSize(hint, core.FONT, scale * 0.78, thick)
                hx = max(10, (w - hw) // 2)
                hy = h - 18
                core.filled_rect(out, (hx - 10, hy - hh - 8), (hx + hw + 10, hy + 8), (23, 19, 0), 0.72, 6)
                cv2.putText(out, hint, (hx, hy), core.FONT, scale * 0.78, (0, 210, 255), thick, cv2.LINE_AA)
        return out

    def _annotate(self, frame, results, fps, frame_idx, tot_frames, conf, recording, paused, label):
        if not self.show_hud_var.get():
            return self._annotate_compact(frame, results, fps, frame_idx, tot_frames, conf, recording, label, with_bar=False)
        # Full 4K thesis HUD has a fixed 560px sidebar — use responsive HUD below 1600px width
        if frame.shape[1] < 1600:
            return self._annotate_compact(frame, results, fps, frame_idx, tot_frames, conf, recording, label, with_bar=True)
        return core.render_frame(frame, results, fps, frame_idx, tot_frames, conf, recording, paused, 1.0, label)

    def _run_image(self, run_id: int):
        try:
            self._ensure_model()
            path = self.media_path.get()
            frame = imread_unicode(path)
            if frame is None:
                raise RuntimeError(f"Could not read image: {path}")
            h, w = frame.shape[:2]
            K = make_intrinsics(w, h)
            conf = float(self.conf_var.get())
            self._set_status(f"Detecting objects in {os.path.basename(path)}...")
            t0 = time.perf_counter()
            results = core.process_frame(frame, self.model, self.class_map, K, conf)
            ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / max(ms, 1.0)
            out = self._annotate(frame, results, fps, 1, 1, conf, False, False, os.path.basename(path))

            saved_path = None
            if self.auto_save_var.get():
                out_dir = self.output_dir.get()
                os.makedirs(out_dir, exist_ok=True)
                stem = os.path.splitext(os.path.basename(path))[0]
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                saved_path = os.path.join(out_dir, f"{stem}_detected_{ts}.png")
                if not imwrite_unicode(saved_path, out):
                    saved_path = None

            def _ui():
                if run_id != self._run_id:
                    return
                self._last_annotated = out
                self._display_bgr(out)
                self._update_table(results, fps, "1 / 1")
                self.btn_save.config(state="normal")
                self.progress["value"] = 100

            self.root.after(0, _ui)
            summary = f"Detected {len(results)} object(s) in {ms:.0f} ms (confidence ≥ {conf:.2f})."
            msg = f"Saved: {os.path.basename(saved_path)}" if saved_path else summary
            self._finish_run(run_id, msg, saved_path=saved_path, summary=summary)
        except Exception as e:
            log_event(f"[IMAGE] ERROR: {traceback.format_exc()}")
            self._finish_run(run_id, f"Error: {e}", error_title="Image Detection Error", error_detail=str(e))

    def _run_stream(self, run_id: int):
        cap = None
        writer = None
        rec_path = None
        cam_lock_held = False
        mode = self.mode.get()
        try:
            self._ensure_model()
            first_frame = None
            if mode == "webcam":
                cam_idx, req_w, req_h = self._get_cam_params()
                self._set_status(f"Opening Webcam #{cam_idx} ({req_w}×{req_h})...")
                self._cam_lock.acquire()
                cam_lock_held = True
                cap, first_frame, bname, err = open_webcam(cam_idx, req_w, req_h, retries=12)
                if cap is None or first_frame is None:
                    self._finish_run(run_id, f"Webcam #{cam_idx} failed to open.", error_title="Webcam Error", error_detail=err)
                    return
                self._cam_backend_name = bname
                fh, fw = first_frame.shape[:2]
                label = f"Cam {cam_idx} ({bname})"
                tot = 0
                raw_fps = cap.get(cv2.CAP_PROP_FPS)
                # DSHOW frequently returns -1.0 or 0.0; measure or default safely for CPU inference
                sfps = 5.0 if (not raw_fps or raw_fps < 1.0 or raw_fps > 60.0) else min(15.0, float(raw_fps))
                self.root.after(0, lambda i=cam_idx, w_=fw, h_=fh, b=bname: self.file_lbl.config(text=f"Webcam #{i} · {w_}×{h_} · {b} (Live)"))
            else:
                path = self.media_path.get()
                cap = cv2.VideoCapture(path)
                if not cap.isOpened():
                    raise RuntimeError(f"Could not open video: {path}")
                ret0, first_frame = cap.read()
                if not ret0 or first_frame is None or first_frame.size == 0:
                    raise RuntimeError(f"Could not read frames from video: {path}")
                fh, fw = first_frame.shape[:2]
                label = os.path.basename(path)
                tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                raw_fps = cap.get(cv2.CAP_PROP_FPS)
                sfps = float(raw_fps) if (raw_fps and 1.0 <= raw_fps <= 240.0) else 30.0

            K = make_intrinsics(fw, fh)
            recording = bool(self.auto_save_var.get())
            if recording:
                out_dir = self.output_dir.get()
                os.makedirs(out_dir, exist_ok=True)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                stem = f"webcam_cam{self.cam_index_var.get()}" if mode == "webcam" else os.path.splitext(label)[0]
                rec_path = os.path.join(out_dir, f"{stem}_detected_{ts}.mp4")
                writer = cv2.VideoWriter(rec_path, cv2.VideoWriter_fourcc(*"mp4v"), sfps, (fw, fh))
                if not writer.isOpened():
                    log_event(f"[STREAM] VideoWriter failed to open: {rec_path} fps={sfps} size={fw}x{fh}")
                    writer = None
                    recording = False
                    rec_path = None
                else:
                    log_event(f"[STREAM] Recording MP4 -> {rec_path} ({fw}x{fh} @ {sfps:.1f} FPS)")

            raw_count = 0
            consec_fail = 0
            last_out = None
            last_results = []
            fps = 0.0
            fps_buf = deque(maxlen=20)
            self._set_status(f"Running on {label} ({fw}×{fh}){' [AUTO-SAVING MP4]' if recording else ''}...")

            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    time.sleep(0.05)
                    continue

                t0 = time.perf_counter()
                if first_frame is not None:
                    ret, frame = True, first_frame
                    first_frame = None
                else:
                    ret, frame = cap.read()

                if not ret or frame is None or frame.size == 0:
                    if mode == "webcam":
                        consec_fail += 1
                        if consec_fail <= 20:
                            time.sleep(0.05)
                            continue
                        log_event(f"[WEBCAM] Lost stream after {consec_fail} consecutive failed reads.")
                        self._finish_run(
                            run_id,
                            "Webcam stream disconnected.",
                            saved_path=rec_path if (writer and raw_count > 0) else None,
                            error_title="Webcam Disconnected",
                            error_detail="Lost frames from the webcam (20 consecutive read failures).\nCheck the camera connection and ensure no other app took over the camera.",
                        )
                        return
                    break

                consec_fail = 0
                raw_count += 1
                skip = max(1, int(self.skip_var.get()))
                conf = float(self.conf_var.get())

                if skip > 1 and (raw_count - 1) % skip != 0 and last_out is not None:
                    if mode == "webcam":
                        # Keep webcam preview fluid by rendering latest boxes on fresh live frame
                        live_out = self._annotate(frame, last_results, fps, raw_count, tot, conf, recording, False, label)
                        if writer is not None:
                            writer.write(live_out)
                        self.root.after(0, lambda o=live_out: (setattr(self, "_last_annotated", o), self._display_bgr(o)) if run_id == self._run_id else None)
                    else:
                        if writer is not None:
                            writer.write(last_out)
                        if tot > 0 and raw_count % 5 == 0:
                            pct = min(100.0, 100.0 * raw_count / tot)
                            self.root.after(0, lambda p=pct: self.progress.configure(value=p) if run_id == self._run_id else None)
                    continue

                results = core.process_frame(frame, self.model, self.class_map, K, conf)
                dt = time.perf_counter() - t0
                fps_buf.append(dt)
                fps = 1.0 / (sum(fps_buf) / len(fps_buf))
                out = self._annotate(frame, results, fps, raw_count, tot, conf, recording, False, label)

                last_results = results
                last_out = out
                if writer is not None:
                    writer.write(out)

                frame_txt = f"{raw_count} / {tot}" if tot > 0 else f"{raw_count} (live)"
                pct = min(100.0, 100.0 * raw_count / tot) if tot > 0 else 0

                def _ui(o=out, r=results, f=fps, ft=frame_txt, p=pct):
                    if run_id != self._run_id:
                        return
                    self._last_annotated = o
                    self._display_bgr(o)
                    self._update_table(r, f, ft)
                    self.btn_save.config(state="normal")
                    if tot > 0:
                        self.progress["value"] = p

                self.root.after(0, _ui)

            # Flush writer BEFORE showing export dialog / checking size!
            if writer is not None:
                writer.release()
                writer = None

            summary = f"Processed {raw_count} frames of {label} (average {fps:.1f} FPS)."
            msg = f"Stopped ({raw_count} frames)." if self._stop_event.is_set() else f"Completed {raw_count} frames (avg {fps:.1f} FPS)."
            valid_rec = rec_path if (rec_path and raw_count > 0 and os.path.exists(rec_path) and os.path.getsize(rec_path) > 0) else None
            if valid_rec:
                msg += f" Saved: {os.path.basename(valid_rec)}"
            self._finish_run(run_id, msg, saved_path=valid_rec, summary=summary)
        except Exception as e:
            log_event(f"[STREAM] ERROR ({mode}): {traceback.format_exc()}")
            self._finish_run(run_id, f"Error: {e}", error_title="Stream / Webcam Error" if mode == "webcam" else "Video Error", error_detail=str(e))
        finally:
            if writer is not None:
                writer.release()
            if cap is not None:
                cap.release()
            if cam_lock_held:
                self._cam_lock.release()

    def _save_snapshot(self):
        if self._last_annotated is None:
            return
        out_dir = self.output_dir.get()
        os.makedirs(out_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = filedialog.asksaveasfilename(
            title="Save Annotated Snapshot PNG",
            initialdir=out_dir,
            initialfile=f"snapshot_{ts}.png",
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg")],
        )
        if not save_path:
            return
        if imwrite_unicode(save_path, self._last_annotated):
            self._record_saved(save_path, "Annotated snapshot saved successfully.", show_dialog=True)
        else:
            messagebox.showerror("Save Failed", f"Could not write file:\n{save_path}")

    def _on_close(self):
        self._cam_preview_token += 1
        self._stop_event.set()
        self._pause_event.clear()
        self._exit_fullscreen()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.5)
        self.root.destroy()


def run_webcam_self_test():
    """Headless webcam + YOLO + compact HUD + VideoWriter diagnostic for frozen/source builds."""
    os.makedirs(DEFAULT_OUTPUT_DIR, exist_ok=True)
    report_path = os.path.join(DEFAULT_OUTPUT_DIR, "webcam_selftest.log")
    lines = []
    def emit(s):
        msg = f"[{datetime.now().strftime('%H:%M:%S')}] {s}"
        lines.append(msg)
        log_event(s)
    try:
        emit(f"SELF-TEST START frozen={getattr(sys, 'frozen', False)} cv2={cv2.__version__} model={DEFAULT_MODEL}")
        cap, frame, bname, err = open_webcam(0, 640, 480, retries=12)
        if cap is None or frame is None:
            emit(f"FAIL open_webcam: {err}")
            return 2
        fh, fw = frame.shape[:2]
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        emit(f"OK camera backend={bname} actual={fw}x{fh} prop_fps={raw_fps} mean={frame.mean():.1f}")
        cap.release()

        model = YOLO(DEFAULT_MODEL)
        cmap = core.build_class_map_from_model(model)
        K = make_intrinsics(fw, fh)
        t0 = time.perf_counter()
        results = core.process_frame(frame, model, cmap, K, core.CONF_THRESHOLD)
        ms = (time.perf_counter() - t0) * 1000.0
        emit(f"OK yolo inference ms={ms:.1f} detections={len(results)}")

        # Render compact overlay directly without Tk mainloop
        dummy = object.__new__(BottlePoseGUI)
        out = dummy._annotate_compact(frame, results, 1000.0 / max(ms, 1.0), 1, 0, core.CONF_THRESHOLD, True, f"Cam 0 ({bname})", with_bar=True)
        assert out.shape == frame.shape, f"Shape mismatch {out.shape} vs {frame.shape}"
        emit(f"OK annotate_compact shape={out.shape}")

        # Verify VideoWriter with safe FPS (handles DSHOW -1.0!)
        sfps = 5.0 if (not raw_fps or raw_fps < 1.0 or raw_fps > 60.0) else min(15.0, float(raw_fps))
        test_mp4 = os.path.join(DEFAULT_OUTPUT_DIR, "_webcam_selftest.mp4")
        writer = cv2.VideoWriter(test_mp4, cv2.VideoWriter_fourcc(*"mp4v"), sfps, (fw, fh))
        if not writer.isOpened():
            emit(f"FAIL VideoWriter not opened fps={sfps}")
            return 3
        for _ in range(3):
            writer.write(out)
        writer.release()
        sz = os.path.getsize(test_mp4) if os.path.exists(test_mp4) else 0
        try:
            os.remove(test_mp4)
        except OSError:
            pass
        if sz <= 0:
            emit("FAIL VideoWriter wrote 0 bytes")
            return 4
        emit(f"OK VideoWriter wrote {sz} bytes @ {sfps:.1f} FPS")
        emit("SELF-TEST PASSED")
        return 0
    except Exception:
        emit("FAIL EXCEPTION:\n" + traceback.format_exc())
        return 1
    finally:
        try:
            with open(report_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except Exception:
            pass


def main():
    if "--self-test-webcam" in sys.argv:
        sys.exit(run_webcam_self_test())
    root = tk.Tk()
    BottlePoseGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
