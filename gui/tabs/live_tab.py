"""
Live Face Recognition & Real-Time Attendance Tab.
"""
from __future__ import annotations
import time
from typing import TYPE_CHECKING, Optional, List, Dict, Any
import tkinter as tk
from tkinter import ttk
import cv2
from PIL import Image, ImageTk

if TYPE_CHECKING:
    from gui.app import FaceRecognitionApp


class LiveRecognitionTab(ttk.Frame):
    """Real-time camera feed with face detection bounding boxes, identity recognition, and auto-attendance."""

    def __init__(self, parent: ttk.Notebook, app: "FaceRecognitionApp"):
        super().__init__(parent)
        self.app = app

        # State flags
        self.recognition_enabled = tk.BooleanVar(value=True)
        self.attendance_enabled = tk.BooleanVar(value=True)
        self.show_landmarks = tk.BooleanVar(value=False)

        # FPS metrics
        self._prev_time = time.time()
        self._fps = 0.0

        # UI references
        self._photo_ref: Optional[ImageTk.PhotoImage] = None

        self._build_ui()

    def _build_ui(self) -> None:
        """Construct tab layout."""
        # Main split container: Left (Video Feed), Right (Live Dashboard & Controls)
        container = ttk.Frame(self, padding=12)
        container.pack(fill=tk.BOTH, expand=True)

        # Left: Video Feed Panel
        video_panel = ttk.LabelFrame(container, text=" Live Camera Feed ", padding=8)
        video_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        self.canvas = tk.Canvas(video_panel, bg="#121212", width=640, height=480, highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Status & Notification bar
        self.status_var = tk.StringVar(value="System Ready. Real-time recognition active.")
        status_label = ttk.Label(
            video_panel,
            textvariable=self.status_var,
            font=("Segoe UI", 10, "italic"),
            foreground="#007acc",
        )
        status_label.pack(side=tk.BOTTOM, fill=tk.X, pady=(6, 0))

        # Right: Control & Analytics Panel
        right_panel = ttk.Frame(container, width=320)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y)
        right_panel.pack_propagate(False)

        # 1. Quick Stats Cards
        stats_frame = ttk.LabelFrame(right_panel, text=" Today's Attendance Overview ", padding=10)
        stats_frame.pack(fill=tk.X, pady=(0, 12))

        self.stat_present_var = tk.StringVar(value="0")
        self.stat_total_var = tk.StringVar(value="0")
        self.stat_rate_var = tk.StringVar(value="0.0%")

        # Stat rows
        self._add_stat_row(stats_frame, "Present Today:", self.stat_present_var, "#28a745")
        self._add_stat_row(stats_frame, "Total Enrolled:", self.stat_total_var, "#17a2b8")
        self._add_stat_row(stats_frame, "Turnout Rate:", self.stat_rate_var, "#ffc107")

        # 2. Last Recognized Card
        recent_frame = ttk.LabelFrame(right_panel, text=" Last Detected Activity ", padding=10)
        recent_frame.pack(fill=tk.X, pady=(0, 12))

        self.last_name_var = tk.StringVar(value="None")
        self.last_code_var = tk.StringVar(value="--")
        self.last_time_var = tk.StringVar(value="--:--:--")
        self.last_conf_var = tk.StringVar(value="--")

        self._add_stat_row(recent_frame, "Name:", self.last_name_var)
        self._add_stat_row(recent_frame, "ID Code:", self.last_code_var)
        self._add_stat_row(recent_frame, "Timestamp:", self.last_time_var)
        self._add_stat_row(recent_frame, "Confidence:", self.last_conf_var)

        # 3. Stream Controls
        controls_frame = ttk.LabelFrame(right_panel, text=" Recognition Controls ", padding=10)
        controls_frame.pack(fill=tk.X, pady=(0, 12))

        ttk.Checkbutton(
            controls_frame,
            text="Enable Face Recognition",
            variable=self.recognition_enabled,
        ).pack(anchor=tk.W, pady=3)

        ttk.Checkbutton(
            controls_frame,
            text="Auto-Mark Attendance",
            variable=self.attendance_enabled,
        ).pack(anchor=tk.W, pady=3)

        ttk.Checkbutton(
            controls_frame,
            text="Show Facial Landmarks",
            variable=self.show_landmarks,
        ).pack(anchor=tk.W, pady=3)

        # Cooldown notice
        cooldown_lbl = ttk.Label(
            controls_frame,
            text="* Attendance cooldown: 5 minutes",
            font=("Segoe UI", 8),
            foreground="#888888",
        )
        cooldown_lbl.pack(anchor=tk.W, pady=(6, 0))

        # Refresh stats button
        ttk.Button(
            right_panel,
            text="Refresh Statistics",
            command=self.refresh_stats,
        ).pack(fill=tk.X, pady=(4, 0))

        self.refresh_stats()

    def _add_stat_row(
        self,
        parent: ttk.Frame,
        label: str,
        variable: tk.StringVar,
        color: Optional[str] = None,
    ) -> None:
        """Helper to create labeled stat rows."""
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text=label, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        val_lbl = ttk.Label(row, textvariable=variable, font=("Segoe UI", 9))
        if color:
            val_lbl.configure(foreground=color)
        val_lbl.pack(side=tk.RIGHT)

    def refresh_stats(self) -> None:
        """Update attendance overview counters."""
        stats = self.app.attendance_mgr.get_summary()
        self.stat_present_var.set(str(stats["total_present"]))
        self.stat_total_var.set(str(stats["total_registered"]))
        self.stat_rate_var.set(f"{stats['attendance_percentage']}%")

    def process_frame(self, frame: cv2.Mat) -> cv2.Mat:
        """
        Detect faces, recognize identities, mark attendance, and draw bounding box overlays.
        """
        # Calculate FPS
        curr_time = time.time()
        dt = curr_time - self._prev_time
        self._prev_time = curr_time
        if dt > 0:
            self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt)

        # Detect faces
        detections = self.app.detector.detect(frame)

        for det in detections:
            x, y, w, h = det.bbox

            # Default styling for unknown / detection only
            box_color = (0, 0, 255)  # Red (BGR)
            label_text = f"Face ({det.score:.2f})"

            if self.recognition_enabled.get():
                # Extract 128D embedding
                feature = self.app.recognizer.extract_feature(
                    frame,
                    raw_face_record=det.raw_face_record,
                    bbox=det.bbox,
                )

                if feature is not None and len(self.app.enrolled_embeddings) > 0:
                    match = self.app.recognizer.match(feature, self.app.enrolled_embeddings)

                    if match.is_match and match.person_id is not None:
                        box_color = (0, 220, 0)  # Green (BGR)
                        label_text = f"{match.name} ({int(match.confidence * 100)}%)"

                        # Update last recognized card
                        self.last_name_var.set(match.name)
                        self.last_code_var.set(match.person_code)
                        self.last_time_var.set(time.strftime("%H:%M:%S"))
                        self.last_conf_var.set(f"{int(match.confidence * 100)}%")

                        # Auto-mark attendance if enabled
                        if self.attendance_enabled.get():
                            success, msg = self.app.attendance_mgr.mark_attendance(
                                person_id=match.person_id,
                                person_code=match.person_code,
                                person_name=match.name,
                                confidence=match.confidence,
                            )
                            if success:
                                self.status_var.set(f"[SUCCESS] {msg}")
                                self.refresh_stats()
                            else:
                                self.status_var.set(f"[INFO] {msg}")
                    else:
                        label_text = "Unknown"
                        box_color = (0, 0, 230)
                else:
                    label_text = "Unknown (No Profiles)" if len(self.app.enrolled_embeddings) == 0 else "Unknown"

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)

            # Draw label banner
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x, y - 22), (x + tw + 10, y), box_color, -1)
            cv2.putText(
                frame,
                label_text,
                (x + 5, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            # Draw facial landmarks if enabled
            if self.show_landmarks.get() and det.landmarks is not None:
                for lx, ly in det.landmarks:
                    cv2.circle(frame, (int(lx), int(ly)), 3, (255, 255, 0), -1)

        # Draw HUD info (FPS & Enrolled count)
        hud_text = f"FPS: {self._fps:.1f} | Enrolled: {len(self.app.enrolled_embeddings)}"
        cv2.putText(frame, hud_text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

        return frame

    def render_frame_to_canvas(self, frame: cv2.Mat) -> None:
        """Render processed OpenCV frame onto Tkinter Canvas."""
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Scale to canvas size
        cw = max(100, self.canvas.winfo_width())
        ch = max(100, self.canvas.winfo_height())
        if cw > 1 and ch > 1:
            rgb_frame = cv2.resize(rgb_frame, (cw, ch), interpolation=cv2.INTER_AREA)

        # Convert to PIL and ImageTk
        pil_img = Image.fromarray(rgb_frame)
        self._photo_ref = ImageTk.PhotoImage(image=pil_img)

        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self._photo_ref)
