"""
Configuration settings for the Face Recognition & Attendance System.
"""
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# Storage Subdirectories
DB_DIR = DATA_DIR / "db"
FACES_DIR = DATA_DIR / "faces"
EXPORTS_DIR = DATA_DIR / "exports"

# Database Configuration
DATABASE_PATH = DB_DIR / "face_system.db"

# Model File Paths
YUNET_MODEL_FILE = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL_FILE = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
HAAR_CASCADE_FILE = MODELS_DIR / "haarcascade_frontalface_default.xml"
LBPH_MODEL_FILE = MODELS_DIR / "lbph_model.yml"

# Model Download URLs (Official OpenCV Model Zoo releases)
YUNET_DOWNLOAD_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
SFACE_DOWNLOAD_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)

# Camera Configuration
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# Detection & Recognition Thresholds
# YuNet detection confidence score (0.0 - 1.0)
DETECTION_THRESHOLD = 0.80
NMS_THRESHOLD = 0.3
TOP_K = 5000

# SFace Matching Thresholds
# OpenCV FaceRecognizerSF_FR_COSINE returns cosine similarity (higher is more similar).
# Official OpenCV threshold for positive identity match is >= 0.363
COSINE_SIMILARITY_THRESHOLD = 0.363
COSINE_DISTANCE_THRESHOLD = 0.363  # Alias for backward compatibility
L2_DISTANCE_THRESHOLD = 1.128

# Attendance Settings
ATTENDANCE_COOLDOWN_MINUTES = 5  # Minutes before same user can be logged again
DEFAULT_STATUS = "Present"

# Ensure required directories exist
for directory in (DATA_DIR, MODELS_DIR, DB_DIR, FACES_DIR, EXPORTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)
