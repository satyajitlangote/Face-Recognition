"""
Unit tests for AttendanceManager, cooldown suppression, and CSV export.
"""
import unittest
import tempfile
from pathlib import Path
from datetime import datetime

from core.database import DatabaseManager
from core.attendance import AttendanceManager


class TestAttendanceManager(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self.temp_dir.name) / "test_attendance.db"
        self.db = DatabaseManager(self.db_path)
        self.mgr = AttendanceManager(self.db, cooldown_minutes=5)

        # Register sample person
        self.pid = self.db.register_person(
            person_code="EMP-100",
            name="Bob Builder",
            department="Operations",
        )

    def tearDown(self):
        import gc
        del self.mgr
        del self.db
        gc.collect()
        self.temp_dir.cleanup()

    def test_first_attendance_succeeds(self):
        """First check-in should succeed."""
        success, msg = self.mgr.mark_attendance(
            person_id=self.pid,
            person_code="EMP-100",
            person_name="Bob Builder",
            confidence=0.95,
        )
        self.assertTrue(success)
        self.assertIn("marked", msg.lower())

    def test_cooldown_duplicate_suppression(self):
        """Immediate second check-in should be rejected by cooldown."""
        # First log
        ok1, _ = self.mgr.mark_attendance(self.pid, "EMP-100", "Bob Builder", 0.95)
        self.assertTrue(ok1)

        # Second immediate log
        ok2, msg2 = self.mgr.mark_attendance(self.pid, "EMP-100", "Bob Builder", 0.96)
        self.assertFalse(ok2)
        self.assertIn("already logged", msg2.lower())

    def test_csv_export(self):
        """Verify CSV export writes valid file."""
        self.mgr.mark_attendance(self.pid, "EMP-100", "Bob Builder", 0.92)

        out_csv = Path(self.temp_dir.name) / "test_report.csv"
        res_path = self.mgr.export_to_csv(output_path=out_csv)

        self.assertTrue(res_path.exists())
        content = res_path.read_text(encoding="utf-8")
        self.assertIn("Bob Builder", content)
        self.assertIn("EMP-100", content)


if __name__ == "__main__":
    unittest.main()
