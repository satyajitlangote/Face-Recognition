"""
Flask Web Dashboard for Face Recognition System.
Provides live camera streaming via MJPEG, REST APIs for registration, and attendance analytics.
"""
from __future__ import annotations
import sys
import time
from pathlib import Path
from typing import Generator, List, Dict, Any, Optional
import cv2
import numpy as np
from flask import Flask, render_template, Response, request, jsonify, send_file

# Ensure root directory is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import (
    CAMERA_INDEX,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    FACES_DIR,
    EXPORTS_DIR,
)
from core.database import DatabaseManager
from core.attendance import AttendanceManager
from core.detector import get_face_detector
from core.recognizer import get_face_recognizer
from core.camera import CameraStream
from core.model_downloader import ensure_models_downloaded

app = Flask(
    __name__,
    template_folder=str(ROOT_DIR / "web" / "templates"),
    static_folder=str(ROOT_DIR / "web" / "static"),
)

# Global services
db: Optional[DatabaseManager] = None
attendance_mgr: Optional[AttendanceManager] = None
detector = None
recognizer = None
camera: Optional[CameraStream] = None
enrolled_embeddings: List[Dict[str, Any]] = []


def init_app_services():
    """Initialize models and database for web app."""
    global db, attendance_mgr, detector, recognizer, camera, enrolled_embeddings
    ensure_models_downloaded()
    db = DatabaseManager()
    attendance_mgr = AttendanceManager(db)
    detector = get_face_detector(prefer_yunet=True)
    recognizer = get_face_recognizer()
    enrolled_embeddings = db.get_all_embeddings(model_type="sface")
    camera = CameraStream(src=CAMERA_INDEX, width=CAMERA_WIDTH, height=CAMERA_HEIGHT).start()


def reload_embeddings():
    """Reload enrolled face embeddings from database."""
    global enrolled_embeddings
    if db:
        enrolled_embeddings = db.get_all_embeddings(model_type="sface")


def generate_video_stream() -> Generator[bytes, None, None]:
    """Generator reading camera frames, running face recognition, and streaming MJPEG."""
    global camera, detector, recognizer, attendance_mgr, enrolled_embeddings

    while True:
        if not camera:
            time.sleep(0.05)
            continue

        grabbed, frame = camera.read()
        if not grabbed or frame is None:
            time.sleep(0.02)
            continue

        # Detect faces
        detections = detector.detect(frame)

        for det in detections:
            x, y, w, h = det.bbox
            box_color = (0, 0, 255)
            label_text = "Unknown"

            feature = recognizer.extract_feature(
                frame,
                raw_face_record=det.raw_face_record,
                bbox=det.bbox,
            )

            if feature is not None and len(enrolled_embeddings) > 0:
                match = recognizer.match(feature, enrolled_embeddings)
                if match.is_match and match.person_id is not None:
                    box_color = (0, 220, 0)
                    label_text = f"{match.name} ({int(match.confidence * 100)}%)"

                    # Auto-mark attendance
                    attendance_mgr.mark_attendance(
                        person_id=match.person_id,
                        person_code=match.person_code,
                        person_name=match.name,
                        confidence=match.confidence,
                    )
                else:
                    label_text = "Unknown"

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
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

        # Encode to JPEG
        ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ret:
            continue

        frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )
        time.sleep(0.025)


@app.route("/")
def index():
    """Web dashboard homepage."""
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    """MJPEG streaming endpoint for HTML <img src='/video_feed'>."""
    return Response(
        generate_video_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/stats")
def api_stats():
    """Today's attendance stats."""
    stats = attendance_mgr.get_summary()
    return jsonify(stats)


@app.route("/api/attendance")
def api_attendance():
    """Query attendance logs."""
    target_date = request.args.get("date") or None
    query = request.args.get("query") or None
    logs = db.get_attendance_logs(target_date=target_date, search_query=query, limit=100)
    return jsonify({"logs": logs})


@app.route("/api/persons", methods=["GET"])
def api_get_persons():
    """List all registered persons."""
    persons = db.get_all_persons()
    return jsonify({"persons": persons})


@app.route("/api/persons/<int:person_id>", methods=["DELETE"])
def api_delete_person(person_id: int):
    """Delete a registered person profile."""
    person = db.get_person_by_id(person_id)
    if not person:
        return jsonify({"success": False, "error": "Person not found"}), 404

    success = db.delete_person(person_id)
    if success:
        photo_path = person.get("photo_path")
        if photo_path and Path(photo_path).exists():
            try:
                Path(photo_path).unlink()
            except OSError:
                pass
        reload_embeddings()
        return jsonify({"success": True})
    return jsonify({"success": False, "error": "Database deletion failed"}), 500


@app.route("/api/register", methods=["POST"])
def api_register():
    """Register a new person from file upload or camera snapshot."""
    code = request.form.get("person_code", "").strip()
    name = request.form.get("name", "").strip()
    dept = request.form.get("department", "").strip()
    role = request.form.get("role", "Employee").strip()
    email = request.form.get("email", "").strip()

    if not code or not name:
        return jsonify({"success": False, "error": "Code and Name are required"}), 400

    existing = db.get_person_by_code(code)
    if existing:
        return jsonify({"success": False, "error": f"Person code '{code}' already exists"}), 400

    # Check for image file in request
    file = request.files.get("photo")
    if file and file.filename:
        # Decode uploaded image
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    else:
        # Use snapshot from current camera
        grabbed, frame = camera.read()
        if not grabbed or frame is None:
            return jsonify({"success": False, "error": "Could not capture image from camera"}), 400
        img = frame

    # Detect face
    detections = detector.detect(img)
    if len(detections) == 0:
        return jsonify({"success": False, "error": "No face detected in image. Please ensure face is clearly visible."}), 400
    if len(detections) > 1:
        return jsonify({"success": False, "error": f"Multiple faces ({len(detections)}) detected. Only 1 face allowed."}), 400

    det = detections[0]
    feature = recognizer.extract_feature(img, raw_face_record=det.raw_face_record, bbox=det.bbox)
    if feature is None:
        return jsonify({"success": False, "error": "Could not extract face embedding from detected face"}), 400

    # Save face image
    FACES_DIR.mkdir(parents=True, exist_ok=True)
    photo_path = FACES_DIR / f"{code}_{int(time.time())}.jpg"
    cv2.imwrite(str(photo_path), img)

    # Store in database
    person_id = db.register_person(
        person_code=code,
        name=name,
        department=dept,
        role=role,
        email=email,
        photo_path=str(photo_path),
        embedding=feature,
        model_type="sface",
    )

    reload_embeddings()
    return jsonify({"success": True, "person_id": person_id, "name": name})


@app.route("/api/export")
def api_export():
    """Download attendance report as CSV."""
    target_date = request.args.get("date") or None
    csv_path = attendance_mgr.export_to_csv(target_date=target_date)
    return send_file(csv_path, as_attachment=True, download_name=csv_path.name)


def run_web(host="127.0.0.1", port=5000, debug=False):
    """Launch Flask web application."""
    init_app_services()
    print(f"\n=======================================================")
    print(f" Face Recognition Web Dashboard running at:")
    print(f" http://{host}:{port}")
    print(f"=======================================================\n")
    app.run(host=host, port=port, debug=debug, threaded=True)


if __name__ == "__main__":
    run_web()
