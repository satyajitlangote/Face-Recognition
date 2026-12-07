"""
Face Enrollment & User Registration Tab.
"""
from __future__ import annotations
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Optional
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk

from config import FACES_DIR

if TYPE_CHECKING:
    from gui.app import FaceRecognitionApp


class RegisterTab(ttk.Frame):
    """Enroll a new person with webcam snapshot or image upload, extracting 128D face features."""

    def __init__(self, parent: ttk.Notebook, app: "FaceRecognitionApp"):
        super().__init__(parent)
        self.app = app

        # Form variables
        self.code_var = tk.StringVar()
        self.name_var = tk.StringVar()
        self.dept_var = tk.StringVar()
        self.role_var = tk.StringVar(value="Employee")
        self.email_var = tk.StringVar()

        # Captured face state
        self.captured_frame: Optional[np.ndarray] = None
        self.extracted_feature: Optional[np.ndarray] = None
        self._preview_photo_ref: Optional[ImageTk.PhotoImage] = None

        self._build_ui()

    def _build_ui(self) -> None:
        """Construct registration form and photo capture preview."""
        container = ttk.Frame(self, padding=16)
        container.pack(fill=tk.BOTH, expand=True)

        # Left: Form inputs
        form_frame = ttk.LabelFrame(container, text=" Person Details ", padding=14)
        form_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 16))

        # Fields
        self._add_entry(form_frame, "Person Code / ID: *", self.code_var, "e.g. EMP-101, STU-205")
        self._add_entry(form_frame, "Full Name: *", self.name_var, "e.g. Alice Smith")
        self._add_entry(form_frame, "Department:", self.dept_var, "e.g. Engineering, Sales")

        # Role dropdown
        role_label = ttk.Label(form_frame, text="Role / Designation:", font=("Segoe UI", 9, "bold"))
        role_label.pack(anchor=tk.W, pady=(8, 2))
        role_combo = ttk.Combobox(
            form_frame,
            textvariable=self.role_var,
            values=["Employee", "Student", "Faculty", "Contractor", "Visitor", "Administrator"],
            state="readonly",
        )
        role_combo.pack(fill=tk.X, pady=(0, 8))

        self._add_entry(form_frame, "Email Address:", self.email_var, "e.g. alice@example.com")

        # Buttons for action
        action_box = ttk.Frame(form_frame)
        action_box.pack(fill=tk.X, pady=(20, 0))

        submit_btn = ttk.Button(
            action_box,
            text="✓ Complete Registration",
            command=self.submit_registration,
        )
        submit_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        reset_btn = ttk.Button(
            action_box,
            text="Reset Form",
            command=self.reset_form,
        )
        reset_btn.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        # Right: Face Capture & Preview
        preview_frame = ttk.LabelFrame(container, text=" Face Photo Capture ", padding=14)
        preview_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False, padx=(0, 0))

        self.preview_canvas = tk.Canvas(preview_frame, bg="#1a1a1a", width=320, height=240, highlightthickness=0)
        self.preview_canvas.pack(pady=(0, 10))

        self.quality_var = tk.StringVar(value="No snapshot captured yet.")
        self.quality_label = ttk.Label(
            preview_frame,
            textvariable=self.quality_var,
            font=("Segoe UI", 9),
            foreground="#aaaaaa",
            wraplength=310,
        )
        self.quality_label.pack(fill=tk.X, pady=(0, 10))

        # Capture Buttons
        capture_btn = ttk.Button(
            preview_frame,
            text="📷 Capture from Live Camera",
            command=self.capture_from_camera,
        )
        capture_btn.pack(fill=tk.X, pady=3)

        upload_btn = ttk.Button(
            preview_frame,
            text="📁 Browse Photo from File...",
            command=self.browse_photo_file,
        )
        upload_btn.pack(fill=tk.X, pady=3)

    def _add_entry(self, parent: ttk.Frame, label_text: str, variable: tk.StringVar, placeholder: str = "") -> None:
        """Helper to create labeled form entries."""
        lbl = ttk.Label(parent, text=label_text, font=("Segoe UI", 9, "bold"))
        lbl.pack(anchor=tk.W, pady=(6, 2))
        entry = ttk.Entry(parent, textvariable=variable)
        entry.pack(fill=tk.X, pady=(0, 6))

    def capture_from_camera(self) -> None:
        """Capture the current frame from active camera stream and process for face detection."""
        grabbed, frame = self.app.camera_stream.read()
        if not grabbed or frame is None:
            messagebox.showerror("Camera Error", "Failed to grab frame from camera stream.")
            return

        self._process_and_preview_image(frame)

    def browse_photo_file(self) -> None:
        """Open file dialog to load an existing photo from disk."""
        file_path = filedialog.askopenfilename(
            title="Select Face Photo",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All Files", "*.*")],
        )
        if not file_path:
            return

        image = cv2.imread(file_path)
        if image is None:
            messagebox.showerror("Error", "Could not decode selected image file.")
            return

        self._process_and_preview_image(image)

    def _process_and_preview_image(self, image: np.ndarray) -> None:
        """Run face detector on candidate image and display alignment."""
        detections = self.app.detector.detect(image)

        if len(detections) == 0:
            self.quality_var.set("⚠ No face detected! Please ensure face is centered and well lit.")
            self.quality_label.configure(foreground="#ff4444")
            self.captured_frame = None
            self.extracted_feature = None
        elif len(detections) > 1:
            self.quality_var.set(f"⚠ Multiple faces detected ({len(detections)})! Exactly 1 face required.")
            self.quality_label.configure(foreground="#ffbb33")
            self.captured_frame = None
            self.extracted_feature = None
        else:
            # Exactly 1 face detected
            det = detections[0]
            feature = self.app.recognizer.extract_feature(
                image,
                raw_face_record=det.raw_face_record,
                bbox=det.bbox,
            )

            if feature is not None:
                self.captured_frame = image.copy()
                self.extracted_feature = feature
                self.quality_var.set("✓ High quality face detected and aligned successfully.")
                self.quality_label.configure(foreground="#28a745")

                # Draw bounding box for preview
                x, y, w, h = det.bbox
                annotated = image.copy()
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
                image = annotated
            else:
                self.quality_var.set("⚠ Could not extract face features from detected face.")
                self.quality_label.configure(foreground="#ff4444")

        # Render preview
        self._display_preview(image)

    def _display_preview(self, image: np.ndarray) -> None:
        """Show resized image on preview canvas."""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        cw, ch = 320, 240
        rgb = cv2.resize(rgb, (cw, ch), interpolation=cv2.INTER_AREA)

        pil_img = Image.fromarray(rgb)
        self._preview_photo_ref = ImageTk.PhotoImage(image=pil_img)
        self.preview_canvas.delete("all")
        self.preview_canvas.create_image(0, 0, anchor=tk.NW, image=self._preview_photo_ref)

    def submit_registration(self) -> None:
        """Validate and commit registration into database and local face storage."""
        code = self.code_var.get().strip()
        name = self.name_var.get().strip()

        if not code:
            messagebox.showwarning("Validation Error", "Person Code / ID is required.")
            return
        if not name:
            messagebox.showwarning("Validation Error", "Full Name is required.")
            return

        # Check for unique code in DB
        existing = self.app.db.get_person_by_code(code)
        if existing:
            messagebox.showerror(
                "Duplicate ID",
                f"A person with code '{code}' is already registered ({existing['name']}).",
            )
            return

        if self.extracted_feature is None or self.captured_frame is None:
            messagebox.showwarning(
                "Face Missing",
                "Please capture or upload a valid face photo before registering.",
            )
            return

        # Save photo to data/faces/
        FACES_DIR.mkdir(parents=True, exist_ok=True)
        photo_filename = f"{code}_{int(np.random.randint(1000, 9999))}.jpg"
        photo_path = FACES_DIR / photo_filename
        cv2.imwrite(str(photo_path), self.captured_frame)

        # Register in SQLite database
        try:
            person_id = self.app.db.register_person(
                person_code=code,
                name=name,
                department=self.dept_var.get().strip(),
                role=self.role_var.get().strip(),
                email=self.email_var.get().strip(),
                photo_path=str(photo_path),
                embedding=self.extracted_feature,
                model_type="sface",
            )

            # Reload enrolled embeddings in main app
            self.app.reload_enrolled_embeddings()

            # Refresh other tabs
            self.app.live_tab.refresh_stats()
            self.app.management_tab.reload_persons()

            messagebox.showinfo(
                "Registration Successful",
                f"Successfully registered {name} ({code}) with ID #{person_id}!",
            )
            self.reset_form()

        except Exception as e:
            messagebox.showerror("Database Error", f"Failed to register person: {e}")

    def reset_form(self) -> None:
        """Clear form and preview."""
        self.code_var.set("")
        self.name_var.set("")
        self.dept_var.set("")
        self.role_var.set("Employee")
        self.email_var.set("")

        self.captured_frame = None
        self.extracted_feature = None
        self.preview_canvas.delete("all")
        self.quality_var.set("No snapshot captured yet.")
        self.quality_label.configure(foreground="#aaaaaa")
