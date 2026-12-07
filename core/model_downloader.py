"""
Automated downloader for YuNet and SFace deep learning ONNX models.
"""
from __future__ import annotations
import shutil
import sys
from pathlib import Path
from typing import Callable, Optional, Tuple
import requests
import cv2

# Ensure root directory is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import (
    YUNET_MODEL_FILE,
    SFACE_MODEL_FILE,
    HAAR_CASCADE_FILE,
    YUNET_DOWNLOAD_URL,
    SFACE_DOWNLOAD_URL,
    MODELS_DIR,
)


def _download_file(
    url: str,
    target_path: Path,
    chunk_size: int = 65536,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> bool:
    """Download a file with streaming and optional progress callback."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_suffix(".tmp")

    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()

        total_bytes = int(response.headers.get("content-length", 0))
        downloaded = 0

        with open(temp_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if progress_callback and total_bytes > 0:
                        progress_callback(target_path.name, downloaded, total_bytes)

        # Atomic replace
        if temp_path.exists():
            temp_path.replace(target_path)
        return True

    except Exception as e:
        if temp_path.exists():
            temp_path.unlink()
        print(f"Error downloading {url}: {e}")
        return False


def ensure_haar_cascade_available() -> Path:
    """Ensure Haar Cascade XML file is accessible in models directory."""
    if not HAAR_CASCADE_FILE.exists():
        haar_source = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if haar_source.exists():
            shutil.copy(haar_source, HAAR_CASCADE_FILE)
            print(f"Copied built-in Haar Cascade to {HAAR_CASCADE_FILE}")
    return HAAR_CASCADE_FILE


def ensure_models_downloaded(
    progress_callback: Optional[Callable[[str, int, int], None]] = None
) -> Tuple[bool, str]:
    """
    Check if required deep learning models exist, downloading them if missing.
    Returns (success, message).
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_haar_cascade_available()

    success_all = True
    messages = []

    # 1. Check YuNet (Face Detection)
    if not YUNET_MODEL_FILE.exists() or YUNET_MODEL_FILE.stat().st_size < 100000:
        print(f"Downloading YuNet face detection model to {YUNET_MODEL_FILE}...")
        ok = _download_file(YUNET_DOWNLOAD_URL, YUNET_MODEL_FILE, progress_callback=progress_callback)
        if ok:
            messages.append("YuNet detector downloaded successfully.")
        else:
            success_all = False
            messages.append("Failed to download YuNet detector (will use Haar Cascade fallback).")
    else:
        messages.append("YuNet detector already present.")

    # 2. Check SFace (Face Recognition / Embeddings)
    if not SFACE_MODEL_FILE.exists() or SFACE_MODEL_FILE.stat().st_size < 1000000:
        print(f"Downloading SFace face recognition model to {SFACE_MODEL_FILE}...")
        ok = _download_file(SFACE_DOWNLOAD_URL, SFACE_MODEL_FILE, progress_callback=progress_callback)
        if ok:
            messages.append("SFace recognizer downloaded successfully.")
        else:
            success_all = False
            messages.append("Failed to download SFace recognizer.")
    else:
        messages.append("SFace recognizer already present.")

    return success_all, " | ".join(messages)


if __name__ == "__main__":
    def cli_progress(name: str, downloaded: int, total: int):
        pct = (downloaded / total) * 100
        mb_down = downloaded / (1024 * 1024)
        mb_tot = total / (1024 * 1024)
        print(f"\rDownloading {name}: {pct:5.1f}% ({mb_down:.1f}/{mb_tot:.1f} MB)", end="", flush=True)

    print("Checking and downloading models...")
    ok, msg = ensure_models_downloaded(progress_callback=cli_progress)
    print("\nResult:", msg)
