"""
Attendance management logic with duplicate suppression, cooldown windows, and CSV export.
"""
from __future__ import annotations
import csv
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, Tuple, List
from pathlib import Path

from config import ATTENDANCE_COOLDOWN_MINUTES, EXPORTS_DIR
from core.database import DatabaseManager


class AttendanceManager:
    """Handles attendance business logic, cooldown tracking, and reporting."""

    def __init__(self, db: DatabaseManager, cooldown_minutes: int = ATTENDANCE_COOLDOWN_MINUTES):
        self.db = db
        self.cooldown = timedelta(minutes=cooldown_minutes)
        # In-memory fast cache for recent check-ins: {person_id: datetime}
        self._last_logged_cache: Dict[int, datetime] = {}

    def is_eligible_for_logging(self, person_id: int) -> bool:
        """Check if person can be marked present without violating cooldown."""
        now = datetime.now()

        # Check in-memory cache first
        if person_id in self._last_logged_cache:
            if now - self._last_logged_cache[person_id] < self.cooldown:
                return False

        # Fallback to database check
        last_log = self.db.get_last_attendance_for_person(person_id)
        if last_log and last_log.get("timestamp"):
            try:
                log_time = datetime.strptime(last_log["timestamp"], "%Y-%m-%d %H:%M:%S")
                if now - log_time < self.cooldown:
                    self._last_logged_cache[person_id] = log_time
                    return False
            except ValueError:
                pass

        return True

    def mark_attendance(
        self,
        person_id: int,
        person_code: str,
        person_name: str,
        confidence: float = 0.0,
        status: str = "Present",
    ) -> Tuple[bool, str]:
        """
        Attempt to log attendance for a recognized person.
        Returns:
            (success: bool, message: str)
        """
        now = datetime.now()
        if not self.is_eligible_for_logging(person_id):
            remaining_seconds = 0
            if person_id in self._last_logged_cache:
                elapsed = now - self._last_logged_cache[person_id]
                remaining_seconds = max(0, int((self.cooldown - elapsed).total_seconds()))
            minutes, seconds = divmod(remaining_seconds, 60)
            return False, f"{person_name} already logged. Cooldown: {minutes:02d}:{seconds:02d} left"

        # Log to database
        self.db.log_attendance(
            person_id=person_id,
            person_code=person_code,
            person_name=person_name,
            status=status,
            confidence=confidence,
        )
        self._last_logged_cache[person_id] = now
        time_str = now.strftime("%H:%M:%S")
        return True, f"Attendance marked for {person_name} ({person_code}) at {time_str}"

    def export_to_csv(self, target_date: Optional[str] = None, output_path: Optional[Path] = None) -> Path:
        """
        Export attendance logs to a CSV file.
        If target_date is None, exports all recent records.
        """
        logs = self.db.get_attendance_logs(target_date=target_date, limit=5000)

        date_tag = target_date or datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = output_path or (EXPORTS_DIR / f"attendance_report_{date_tag}.csv")
        file_path.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = ["Log ID", "Person Code", "Name", "Date", "Timestamp", "Status", "Confidence"]

        with open(file_path, mode="w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for log in logs:
                writer.writerow({
                    "Log ID": log["id"],
                    "Person Code": log["person_code"],
                    "Name": log["person_name"],
                    "Date": log["date_str"],
                    "Timestamp": log["timestamp"],
                    "Status": log["status"],
                    "Confidence": f"{log['confidence']:.2f}",
                })

        return file_path

    def get_summary(self) -> Dict[str, Any]:
        """Fetch attendance statistics for today."""
        return self.db.get_attendance_stats_today()
