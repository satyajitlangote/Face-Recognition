"""
Main desktop GUI application integrating camera, recognition pipeline, and tabs.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
import tkinter as tk
from tkinter import ttk, messagebox
import cv2

# Ensure root directory is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import (
    YUNET_MODEL_FILE,
    SFACE_MODEL_FILE,
)
from core.database import DatabaseManager
from core.attendance import AttendanceManager
from core.detector import get_face_detector, BaseFaceDetector
from core.recognizer import get_face_recognizer, BaseFaceRecognizer
from core.camera import CameraStream
from core.model_downloader import ensure_models_downloaded

from gui.tabs.live_tab import LiveRecognitionTab
from gui.tabs.register_tab import RegisterTab
from gui.tabs.attendance_tab import AttendanceTab
from gui.tabs.management_tab import ManagementTab


class FaceRecognitionApp:
    """Central Application controller for Desktop GUI."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Face Recognition & Attendance Management System")
        self.root.geometry("1140x760")
        self.root.minsize(980, 640)

        # Apply modern style
        self._apply_theme()

        # Initialize Core Services
        self._init_models_and_services()

        # Build Notebook and Tabs
        self._build_notebook()

        # Start Camera Loop
        self.is_running = True
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.update_video_loop()

    def _apply_theme(self) -> None:
        """Configure ttk styles with a clean modern aesthetic."""
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        # General styling
        style.configure(".", font=("Segoe UI", 9))
        style.configure("TNotebook", tabmargins=[4, 4, 4, 0])
        style.configure("TNotebook.Tab", padding=[16, 8], font=("Segoe UI", 10, "bold"))
        style.map("TNotebook.Tab", background=[("selected", "#0078d4")], foreground=[("selected", "#ffffff")])

        style.configure("TLabelFrame", font=("Segoe UI", 10, "bold"))
        style.configure("TButton", font=("Segoe UI", 9, "bold"), padding=[10, 6])
        style.map("TButton", background=[("active", "#106ebe")])

    def _init_models_and_services(self) -> None:
        """Initialize database, recognition models, and camera stream."""
        # Ensure models exist
        ensure_models_downloaded()

        # Database and Attendance
        self.db = DatabaseManager()
        self.attendance_mgr = AttendanceManager(self.db)

        # AI Models
        self.detector: BaseFaceDetector = get_face_detector(prefer_yunet=True)
        self.recognizer: BaseFaceRecognizer = get_face_recognizer()

        # In-memory enrolled embeddings for microsecond-speed matching
        self.enrolled_embeddings: List[Dict[str, Any]] = []
        self.reload_enrolled_embeddings()

        # Camera Stream (Async threaded)
        self.camera_stream = CameraStream().start()

    def reload_enrolled_embeddings(self) -> None:
        """Fetch all face embeddings from database into memory."""
        self.enrolled_embeddings = self.db.get_all_embeddings(model_type="sface")
        print(f"[App] Loaded {len(self.enrolled_embeddings)} enrolled face embedding(s).")

    def _build_notebook(self) -> None:
        """Build main tabbed interface."""
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Instantiate tabs
        self.live_tab = LiveRecognitionTab(self.notebook, self)
        self.register_tab = RegisterTab(self.notebook, self)
        self.attendance_tab = AttendanceTab(self.notebook, self)
        self.management_tab = ManagementTab(self.notebook, self)

        # Add tabs to notebook
        self.notebook.add(self.live_tab, text="  Live Recognition & Stream  ")
        self.notebook.add(self.register_tab, text="  Register New Face  ")
        self.notebook.add(self.attendance_tab, text="  Attendance Records  ")
        self.notebook.add(self.management_tab, text="  Manage Enrolled Persons  ")

        # Tab change event
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

    def _on_tab_changed(self, event) -> None:
        """Refresh data when user switches tabs."""
        current_tab = self.notebook.index("current")
        if current_tab == 2:  # Attendance Tab
            self.attendance_tab.load_logs()
        elif current_tab == 3:  # Management Tab
            self.management_tab.reload_persons()

    def update_video_loop(self) -> None:
        """Periodically grab frame and render on live tab if visible."""
        if not self.is_running:
            return

        grabbed, frame = self.camera_stream.read()
        if grabbed and frame is not None:
            # Only run heavy face recognition and canvas rendering if Live Tab is active
            current_tab = self.notebook.index("current")
            if current_tab == 0:
                annotated_frame = self.live_tab.process_frame(frame)
                self.live_tab.render_frame_to_canvas(annotated_frame)

        # Schedule next tick (~30 FPS)
        self.root.after(30, self.update_video_loop)

    def on_closing(self) -> None:
        """Gracefully release camera and shutdown application."""
        self.is_running = False
        if hasattr(self, "camera_stream"):
            self.camera_stream.stop()
        self.root.destroy()


def run_gui():
    """Launch the Desktop GUI application."""
    root = tk.Tk()
    app = FaceRecognitionApp(root)
    root.mainloop()


if __name__ == "__main__":
    run_gui()
