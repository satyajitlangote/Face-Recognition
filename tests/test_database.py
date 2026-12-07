"""
Unit tests for DatabaseManager and SQLite persistence.
"""
import unittest
import tempfile
import numpy as np
from pathlib import Path

from core.database import DatabaseManager


class TestDatabaseManager(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self.temp_dir.name) / "test_faces.db"
        self.db = DatabaseManager(self.db_path)

    def tearDown(self):
        import gc
        del self.db
        gc.collect()
        self.temp_dir.cleanup()

    def test_database_initialization(self):
        """Verify tables are created properly."""
        with self.db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = [row["name"] for row in cursor.fetchall()]
            self.assertIn("persons", tables)
            self.assertIn("face_embeddings", tables)
            self.assertIn("attendance_logs", tables)

    def test_register_and_retrieve_person(self):
        """Test person registration with embedding."""
        dummy_embedding = np.random.randn(128).astype(np.float32)

        pid = self.db.register_person(
            person_code="TEST-001",
            name="Alice Wonder",
            department="Engineering",
            role="Lead",
            email="alice@test.com",
            embedding=dummy_embedding,
            model_type="sface",
        )
        self.assertGreater(pid, 0)

        # Retrieve by code
        p = self.db.get_person_by_code("TEST-001")
        self.assertIsNotNone(p)
        self.assertEqual(p["name"], "Alice Wonder")
        self.assertEqual(p["department"], "Engineering")

        # Retrieve embeddings
        all_embs = self.db.get_all_embeddings(model_type="sface")
        self.assertEqual(len(all_embs), 1)
        self.assertEqual(all_embs[0]["person_code"], "TEST-001")
        self.assertEqual(all_embs[0]["embedding"].shape, (128,))
        np.testing.assert_allclose(all_embs[0]["embedding"], dummy_embedding, rtol=1e-5)

    def test_cascade_delete(self):
        """Test deleting person cascades to embeddings and logs."""
        dummy_emb = np.random.randn(128).astype(np.float32)
        pid = self.db.register_person(
            person_code="DEL-01",
            name="Delete Me",
            embedding=dummy_emb,
        )
        self.db.log_attendance(pid, "DEL-01", "Delete Me")

        # Verify exists
        self.assertEqual(len(self.db.get_all_embeddings()), 1)
        self.assertEqual(len(self.db.get_attendance_logs()), 1)

        # Delete
        deleted = self.db.delete_person(pid)
        self.assertTrue(deleted)

        # Verify cascade removal
        self.assertIsNone(self.db.get_person_by_id(pid))
        self.assertEqual(len(self.db.get_all_embeddings()), 0)
        self.assertEqual(len(self.db.get_attendance_logs()), 0)


if __name__ == "__main__":
    unittest.main()
