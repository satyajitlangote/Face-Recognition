"""
Attendance Records & Historical Log Viewer Tab.
"""
from __future__ import annotations
import os
import subprocess
import sys
from datetime import date
from typing import TYPE_CHECKING, Optional
import tkinter as tk
from tkinter import ttk, messagebox

if TYPE_CHECKING:
    from gui.app import FaceRecognitionApp


class AttendanceTab(ttk.Frame):
    """View, search, filter, and export attendance logs."""

    def __init__(self, parent: ttk.Notebook, app: "FaceRecognitionApp"):
        super().__init__(parent)
        self.app = app

        self.search_var = tk.StringVar()
        self.date_var = tk.StringVar()
        self.count_var = tk.StringVar(value="0 records found")

        self._build_ui()
        self.load_logs()

    def _build_ui(self) -> None:
        container = ttk.Frame(self, padding=14)
        container.pack(fill=tk.BOTH, expand=True)

        # Top Filter Toolbar
        filter_frame = ttk.LabelFrame(container, text=" Search & Filters ", padding=10)
        filter_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(filter_frame, text="Search Name / ID:").pack(side=tk.LEFT, padx=(0, 4))
        search_entry = ttk.Entry(filter_frame, textvariable=self.search_var, width=20)
        search_entry.pack(side=tk.LEFT, padx=(0, 14))
        search_entry.bind("<Return>", lambda e: self.load_logs())

        ttk.Label(filter_frame, text="Date (YYYY-MM-DD):").pack(side=tk.LEFT, padx=(0, 4))
        date_entry = ttk.Entry(filter_frame, textvariable=self.date_var, width=14)
        date_entry.pack(side=tk.LEFT, padx=(0, 4))
        date_entry.bind("<Return>", lambda e: self.load_logs())

        ttk.Button(filter_frame, text="Today", command=self.set_today).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(filter_frame, text="All Dates", command=self.clear_date).pack(side=tk.LEFT, padx=(0, 14))

        ttk.Button(filter_frame, text="🔍 Apply Filter", command=self.load_logs).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(filter_frame, text="↺ Refresh", command=self.load_logs).pack(side=tk.LEFT)

        # Middle: Table (Treeview)
        table_frame = ttk.Frame(container)
        table_frame.pack(fill=tk.BOTH, expand=True)

        columns = ("id", "code", "name", "date", "timestamp", "status", "confidence")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", selectmode="browse")

        self.tree.heading("id", text="# Log ID")
        self.tree.heading("code", text="Person Code")
        self.tree.heading("name", text="Full Name")
        self.tree.heading("date", text="Date")
        self.tree.heading("timestamp", text="Timestamp")
        self.tree.heading("status", text="Status")
        self.tree.heading("confidence", text="Confidence")

        self.tree.column("id", width=65, anchor=tk.CENTER)
        self.tree.column("code", width=100, anchor=tk.CENTER)
        self.tree.column("name", width=180, anchor=tk.W)
        self.tree.column("date", width=100, anchor=tk.CENTER)
        self.tree.column("timestamp", width=150, anchor=tk.CENTER)
        self.tree.column("status", width=90, anchor=tk.CENTER)
        self.tree.column("confidence", width=90, anchor=tk.CENTER)

        # Scrollbar
        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)

        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Bottom Bar: Summary & Export
        bottom_frame = ttk.Frame(container, padding=(0, 8, 0, 0))
        bottom_frame.pack(fill=tk.X)

        ttk.Label(bottom_frame, textvariable=self.count_var, font=("Segoe UI", 9, "italic")).pack(side=tk.LEFT)

        export_btn = ttk.Button(
            bottom_frame,
            text="📥 Export to CSV",
            command=self.export_csv,
        )
        export_btn.pack(side=tk.RIGHT)

    def set_today(self) -> None:
        """Set filter date to today."""
        self.date_var.set(date.today().strftime("%Y-%m-%d"))
        self.load_logs()

    def clear_date(self) -> None:
        """Clear date filter."""
        self.date_var.set("")
        self.load_logs()

    def load_logs(self) -> None:
        """Fetch and populate attendance table based on current filters."""
        # Clear existing items
        for item in self.tree.get_children():
            self.tree.delete(item)

        target_date = self.date_var.get().strip() or None
        search_query = self.search_var.get().strip() or None

        logs = self.app.db.get_attendance_logs(
            target_date=target_date,
            search_query=search_query,
            limit=500,
        )

        for log in logs:
            conf_str = f"{int(log['confidence'] * 100)}%" if log["confidence"] > 0 else "--"
            self.tree.insert(
                "",
                tk.END,
                values=(
                    log["id"],
                    log["person_code"],
                    log["person_name"],
                    log["date_str"],
                    log["timestamp"],
                    log["status"],
                    conf_str,
                ),
            )

        self.count_var.set(f"Showing {len(logs)} attendance record(s)")

    def export_csv(self) -> None:
        """Export current filtered logs to CSV."""
        target_date = self.date_var.get().strip() or None
        try:
            file_path = self.app.attendance_mgr.export_to_csv(target_date=target_date)
            resp = messagebox.askyesno(
                "Export Successful",
                f"Attendance report exported to:\n{file_path}\n\nWould you like to open the exports folder?",
            )
            if resp:
                # Open directory in Windows Explorer
                if sys.platform.startswith("win"):
                    os.startfile(str(file_path.parent))
                else:
                    subprocess.Popen(["xdg-open", str(file_path.parent)])
        except Exception as e:
            messagebox.showerror("Export Failed", f"Failed to export CSV: {e}")
