"""
Face Recognition & Attendance System - Unified Launcher.
Run modes:
    py main.py           # Launches Desktop GUI (Default)
    py main.py --web     # Launches Web Dashboard (http://127.0.0.1:5000)
    py main.py --cli     # Launches Headless/OpenCV Window Mode
"""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
import cv2

# Ensure root directory is in sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT
from core.database import DatabaseManager
from core.attendance import AttendanceManager
from core.detector import get_face_detector
from core.recognizer import get_face_recognizer
from core.camera import CameraStream
from core.model_downloader import ensure_models_downloaded


def run_cli_mode(camera_index: int = CAMERA_INDEX):
    """Run pure OpenCV recognition window from command line."""
    print("\n[CLI Mode] Initializing Face Recognition...")
    ensure_models_downloaded()

    db = DatabaseManager()
    attendance_mgr = AttendanceManager(db)
    detector = get_face_detector(prefer_yunet=True)
    recognizer = get_face_recognizer()

    enrolled = db.get_all_embeddings(model_type="sface")
    print(f"[CLI Mode] Loaded {len(enrolled)} enrolled face profiles.")
    print("[CLI Mode] Starting camera stream. Press 'q' to exit window.")

    stream = CameraStream(src=camera_index, width=CAMERA_WIDTH, height=CAMERA_HEIGHT).start()
    prev_time = time.time()

    try:
        while True:
            grabbed, frame = stream.read()
            if not grabbed or frame is None:
                time.sleep(0.01)
                continue

            curr_time = time.time()
            fps = 1.0 / max(1e-5, (curr_time - prev_time))
            prev_time = curr_time

            detections = detector.detect(frame)
            for det in detections:
                x, y, w, h = det.bbox
                box_color = (0, 0, 255)
                label = "Unknown"

                feat = recognizer.extract_feature(frame, raw_face_record=det.raw_face_record, bbox=det.bbox)
                if feat is not None and len(enrolled) > 0:
                    match = recognizer.match(feat, enrolled)
                    if match.is_match and match.person_id is not None:
                        box_color = (0, 255, 0)
                        label = f"{match.name} ({int(match.confidence * 100)}%)"

                        # Auto-mark attendance
                        success, msg = attendance_mgr.mark_attendance(
                            match.person_id,
                            match.person_code,
                            match.name,
                            match.confidence,
                        )
                        if success:
                            print(f"[ATTENDANCE] {msg}")

                # Draw bounding box & text
                cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
                cv2.putText(
                    frame,
                    label,
                    (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    box_color,
                    2,
                    cv2.LINE_AA,
                )

            # Draw FPS
            cv2.putText(
                frame,
                f"FPS: {fps:.1f} | Press 'q' to quit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Face Recognition System (CLI Mode)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    finally:
        stream.stop()
        cv2.destroyAllWindows()
        print("[CLI Mode] Stream closed.")


def main():
    parser = argparse.ArgumentParser(description="Face Recognition & Attendance System")
    parser.add_argument(
        "--mode",
        choices=["gui", "web", "cli"],
        default="gui",
        help="Interface mode: 'gui' (Desktop Tkinter), 'web' (Browser dashboard), or 'cli' (OpenCV window)",
    )
    parser.add_argument("--web", action="store_true", help="Shorthand for --mode web")
    parser.add_argument("--cli", action="store_true", help="Shorthand for --mode cli")
    parser.add_argument("--gui", action="store_true", help="Shorthand for --mode gui")
    parser.add_argument("--port", type=int, default=5000, help="Port for web dashboard (default: 5000)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host for web dashboard (default: 127.0.0.1)")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX, help="Camera index (default: 0)")

    args = parser.parse_args()

    mode = args.mode
    if args.web:
        mode = "web"
    elif args.cli:
        mode = "cli"
    elif args.gui:
        mode = "gui"

    print("=" * 60)
    print("      FACE RECOGNITION & ATTENDANCE MANAGEMENT SYSTEM")
    print("=" * 60)
    print(f"Selected Mode : {mode.upper()}")
    print(f"Working Dir   : {ROOT_DIR}")
    print("=" * 60)

    if mode == "gui":
        from gui.app import run_gui
        run_gui()
    elif mode == "web":
        from web.app import run_web
        run_web(host=args.host, port=args.port)
    elif mode == "cli":
        run_cli_mode(camera_index=args.camera)


if __name__ == "__main__":
    main()
