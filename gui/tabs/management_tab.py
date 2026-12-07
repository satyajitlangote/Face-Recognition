"""
Registered Persons and Enrolled Profile Management Tab.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Dict, Any
import tkinter as tk
from tkinter import ttk, messagebox
import cv2
from PIL import Image, ImageTk

if TYPE_CHECKING:
    from gui.app import FaceRecognitionApp


class ManagementTab(ttk.Frame):
    """View registered users, inspect face profiles, and manage/delete records."""

    def __init__(self, parent: ttk.Notebook, app: "FaceRecognitionApp"):
        super().__init__(parent)
        self.app = app

        self._selected_person: Optional[Dict[str, Any]] = None
        self._photo_ref: Optional[ImageTk.PhotoImage] = None

        self._build_ui()
        self.reload_persons()

    def _build_ui(self) -> None:
        container = ttk.Frame(self, padding=14)
        container.pack(fill=tk.BOTH, expand=True)

        # Left: Person Table
        left_frame = ttk.LabelFrame(container, text=" Enrolled Persons Directory ", padding=8)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        columns = ("id", "code", "name", "dept", "role", "created")
        self.tree = ttk.Treeview(left_frame, columns=columns, show="headings", selectmode="browse")

        self.tree.heading("id", text="# ID")
        self.tree.heading("code", text="Person Code")
        self.tree.heading("name", text="Full Name")
        self.tree.heading("dept", text="Department")
        self.tree.heading("role", text="Role")
        self.tree.heading("created", text="Enrolled On")

        self.tree.column("id", width=50, anchor=tk.CENTER)
        self.tree.column("code", width=100, anchor=tk.CENTER)
        self.tree.column("name", width=160, anchor=tk.W)
        self.tree.column("dept", width=120, anchor=tk.W)
        self.tree.column("role", width=100, anchor=tk.CENTER)
        self.tree.column("created", width=140, anchor=tk.CENTER)

        scrollbar = ttk.Scrollbar(left_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)

        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.tree.bind("<<TreeviewSelect>>", self._on_person_selected)

        # Right: Detail Card
        right_frame = ttk.LabelFrame(container, text=" Profile Details ", padding=12, width=320)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False)
        right_frame.pack_propagate(False)

        # Photo Canvas
        self.photo_canvas = tk.Canvas(right_frame, bg="#1a1a1a", width=180, height=180, highlightthickness=0)
        self.photo_canvas.pack(pady=(0, 12))

        # Details
        self.detail_name = tk.StringVar(value="Select a person")
        self.detail_code = tk.StringVar(value="--")
        self.detail_dept = tk.StringVar(value="--")
        self.detail_role = tk.StringVar(value="--")
        self.detail_email = tk.StringVar(value="--")
        self.detail_created = tk.StringVar(value="--")

        ttk.Label(right_frame, textvariable=self.detail_name, font=("Segoe UI", 12, "bold")).pack(pady=(0, 8))

        self._add_info_row(right_frame, "Person Code:", self.detail_code)
        self._add_info_row(right_frame, "Department:", self.detail_dept)
        self._add_info_row(right_frame, "Role:", self.detail_role)
        self._add_info_row(right_frame, "Email:", self.detail_email)
        self._add_info_row(right_frame, "Enrolled:", self.detail_created)

        # Delete Action Button
        self.delete_btn = ttk.Button(
            right_frame,
            text="🗑 Delete Person Profile",
            command=self.delete_selected_person,
            state=tk.DISABLED,
        )
        self.delete_btn.pack(side=tk.BOTTOM, fill=tk.X, pady=(12, 0))

        refresh_btn = ttk.Button(
            right_frame,
            text="↺ Refresh List",
            command=self.reload_persons,
        )
        refresh_btn.pack(side=tk.BOTTOM, fill=tk.X, pady=(4, 0))

    def _add_info_row(self, parent: ttk.Frame, label: str, var: tk.StringVar) -> None:
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text=label, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        ttk.Label(row, textvariable=var, font=("Segoe UI", 9)).pack(side=tk.RIGHT)

    def reload_persons(self) -> None:
        """Fetch all persons from database into table."""
        for item in self.tree.get_children():
            self.tree.delete(item)

        persons = self.app.db.get_all_persons()
        for p in persons:
            created_str = str(p.get("created_at", ""))[:19]
            self.tree.insert(
                "",
                tk.END,
                iid=str(p["id"]),
                values=(p["id"], p["person_code"], p["name"], p["department"], p["role"], created_str),
            )

        self._reset_details()

    def _on_person_selected(self, event) -> None:
        """Triggered when row selected in treeview."""
        selected_ids = self.tree.selection()
        if not selected_ids:
            return

        person_id = int(selected_ids[0])
        person = self.app.db.get_person_by_id(person_id)
        if not person:
            return

        self._selected_person = person
        self.delete_btn.configure(state=tk.NORMAL)

        self.detail_name.set(person["name"])
        self.detail_code.set(person["person_code"])
        self.detail_dept.set(person.get("department") or "--")
        self.detail_role.set(person.get("role") or "--")
        self.detail_email.set(person.get("email") or "--")
        self.detail_created.set(str(person.get("created_at", ""))[:10])

        # Load photo
        photo_path = person.get("photo_path")
        if photo_path and os.path.exists(photo_path):
            img = cv2.imread(photo_path)
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_rgb = cv2.resize(img_rgb, (180, 180), interpolation=cv2.INTER_AREA)
                pil_img = Image.fromarray(img_rgb)
                self._photo_ref = ImageTk.PhotoImage(image=pil_img)
                self.photo_canvas.delete("all")
                self.photo_canvas.create_image(0, 0, anchor=tk.NW, image=self._photo_ref)
                return

        self.photo_canvas.delete("all")
        self.photo_canvas.create_text(90, 90, text="No Photo Available", fill="#888888")

    def _reset_details(self) -> None:
        self._selected_person = None
        self.detail_name.set("Select a person")
        self.detail_code.set("--")
        self.detail_dept.set("--")
        self.detail_role.set("--")
        self.detail_email.set("--")
        self.detail_created.set("--")
        self.delete_btn.configure(state=tk.DISABLED)
        self.photo_canvas.delete("all")

    def delete_selected_person(self) -> None:
        """Delete currently selected person, remove photo, and reload embeddings."""
        if not self._selected_person:
            return

        name = self._selected_person["name"]
        code = self._selected_person["person_code"]
        pid = self._selected_person["id"]
        photo_path = self._selected_person.get("photo_path")

        confirm = messagebox.askyesno(
            "Confirm Deletion",
            f"Are you sure you want to permanently delete {name} ({code})?\nAll attendance records and face embeddings for this person will be removed.",
        )
        if not confirm:
            return

        # Delete from DB
        success = self.app.db.delete_person(pid)
        if success:
            # Delete photo file if present
            if photo_path and os.path.exists(photo_path):
                try:
                    os.remove(photo_path)
                except OSError:
                    pass

            # Reload embeddings & refresh
            self.app.reload_enrolled_embeddings()
            self.app.live_tab.refresh_stats()
            self.reload_persons()
            messagebox.showinfo("Deleted", f"Profile for {name} has been removed.")
        else:
            messagebox.showerror("Error", "Could not delete person from database.")
