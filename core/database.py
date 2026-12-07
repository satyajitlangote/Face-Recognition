"""
SQLite database management for registered persons, face embeddings, and attendance logs.
"""
from __future__ import annotations
import sqlite3
from contextlib import contextmanager
import numpy as np
from datetime import datetime, date
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

from config import DATABASE_PATH


class DatabaseManager:
    """Manages SQLite database connections and CRUD operations."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path or DATABASE_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_database()

    @contextmanager
    def get_connection(self):
        """Create a connection with row factory, foreign key enforcement, and automatic closure."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
        finally:
            conn.close()

    def init_database(self) -> None:
        """Initialize database tables and indexes."""
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # Persons table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS persons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_code TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL,
                    department TEXT DEFAULT '',
                    role TEXT DEFAULT 'Member',
                    email TEXT DEFAULT '',
                    photo_path TEXT DEFAULT '',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # Face embeddings table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS face_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    model_type TEXT DEFAULT 'sface',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (person_id) REFERENCES persons (id) ON DELETE CASCADE
                );
            """)

            # Attendance logs table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS attendance_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER NOT NULL,
                    person_code TEXT NOT NULL,
                    person_name TEXT NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    date_str TEXT NOT NULL,
                    status TEXT DEFAULT 'Present',
                    confidence REAL DEFAULT 0.0,
                    FOREIGN KEY (person_id) REFERENCES persons (id) ON DELETE CASCADE
                );
            """)

            # Indexes for high performance
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_persons_code ON persons(person_code);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance_logs(date_str);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_attendance_person ON attendance_logs(person_id);")

            conn.commit()

    # ==================== Person Management ====================

    def register_person(
        self,
        person_code: str,
        name: str,
        department: str = "",
        role: str = "Member",
        email: str = "",
        photo_path: str = "",
        embedding: Optional[np.ndarray] = None,
        model_type: str = "sface",
    ) -> int:
        """
        Register a new person and optionally store their face embedding in one transaction.
        Returns the new person id.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO persons (person_code, name, department, role, email, photo_path)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (person_code.strip(), name.strip(), department.strip(), role.strip(), email.strip(), photo_path),
            )
            person_id = cursor.lastrowid

            if embedding is not None and person_id is not None:
                emb_bytes = embedding.astype(np.float32).tobytes()
                cursor.execute(
                    """
                    INSERT INTO face_embeddings (person_id, embedding, model_type)
                    VALUES (?, ?, ?)
                    """,
                    (person_id, emb_bytes, model_type),
                )

            conn.commit()
            return int(person_id)

    def add_face_embedding(self, person_id: int, embedding: np.ndarray, model_type: str = "sface") -> int:
        """Store additional face embedding for an existing person."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            emb_bytes = embedding.astype(np.float32).tobytes()
            cursor.execute(
                """
                INSERT INTO face_embeddings (person_id, embedding, model_type)
                VALUES (?, ?, ?)
                """,
                (person_id, emb_bytes, model_type),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def get_person_by_code(self, person_code: str) -> Optional[Dict[str, Any]]:
        """Find person by unique person_code."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM persons WHERE person_code = ?", (person_code.strip(),))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_person_by_id(self, person_id: int) -> Optional[Dict[str, Any]]:
        """Find person by integer id."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM persons WHERE id = ?", (person_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_all_persons(self) -> List[Dict[str, Any]]:
        """Return list of all registered persons."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM persons ORDER BY name ASC")
            return [dict(row) for row in cursor.fetchall()]

    def delete_person(self, person_id: int) -> bool:
        """Delete a person and cascade-delete embeddings and attendance logs."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM persons WHERE id = ?", (person_id,))
            conn.commit()
            return cursor.rowcount > 0

    def get_all_embeddings(self, model_type: str = "sface") -> List[Dict[str, Any]]:
        """
        Retrieve all stored embeddings along with person metadata for recognition matching.
        Returns list of dicts with keys: person_id, person_code, name, department, embedding (ndarray).
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT e.person_id, e.embedding, p.person_code, p.name, p.department
                FROM face_embeddings e
                JOIN persons p ON e.person_id = p.id
                WHERE e.model_type = ?
                """,
                (model_type,),
            )
            rows = cursor.fetchall()
            results = []
            for row in rows:
                emb_array = np.frombuffer(row["embedding"], dtype=np.float32)
                results.append({
                    "person_id": row["person_id"],
                    "person_code": row["person_code"],
                    "name": row["name"],
                    "department": row["department"],
                    "embedding": emb_array,
                })
            return results

    # ==================== Attendance Logging ====================

    def log_attendance(
        self,
        person_id: int,
        person_code: str,
        person_name: str,
        status: str = "Present",
        confidence: float = 0.0,
    ) -> int:
        """Log an attendance record."""
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S")

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO attendance_logs (person_id, person_code, person_name, timestamp, date_str, status, confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (person_id, person_code, person_name, timestamp_str, date_str, status, round(confidence, 3)),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def get_last_attendance_for_person(self, person_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve most recent attendance log for a given person."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT * FROM attendance_logs
                WHERE person_id = ?
                ORDER BY timestamp DESC
                LIMIT 1
                """,
                (person_id,),
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_attendance_logs(
        self,
        target_date: Optional[str] = None,
        search_query: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        """Query attendance logs with optional date and name/code filters."""
        query = "SELECT * FROM attendance_logs WHERE 1=1"
        params: List[Any] = []

        if target_date:
            query += " AND date_str = ?"
            params.append(target_date)

        if search_query:
            query += " AND (person_name LIKE ? OR person_code LIKE ?)"
            wildcard = f"%{search_query.strip()}%"
            params.extend([wildcard, wildcard])

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]

    def get_attendance_stats_today(self) -> Dict[str, Any]:
        """Summary stats for today's attendance."""
        today_str = date.today().strftime("%Y-%m-%d")
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(DISTINCT person_id) as total_present FROM attendance_logs WHERE date_str = ?", (today_str,))
            row_present = cursor.fetchone()
            total_present = row_present["total_present"] if row_present else 0

            cursor.execute("SELECT COUNT(*) as total_registered FROM persons")
            row_reg = cursor.fetchone()
            total_registered = row_reg["total_registered"] if row_reg else 0

            return {
                "today": today_str,
                "total_present": total_present,
                "total_registered": total_registered,
                "attendance_percentage": round((total_present / total_registered * 100), 1) if total_registered > 0 else 0.0,
            }
