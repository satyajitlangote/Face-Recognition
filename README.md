# Face Recognition & Attendance Management System

A production-ready, modular, and high-performance **Face Recognition and Attendance System** powered by OpenCV Deep Learning (**YuNet** Face Detector + **SFace** 128-dimensional Deep Feature Recognizer) with an offline Haar Cascade fallback.

Designed for complete cross-platform stability on Windows, macOS, and Linux without needing Visual Studio C++ compilers or CMake.

---

## 🌟 Key Features

- **Deep Learning Facial Pipeline**:
  - **Detector**: OpenCV DNN **YuNet** detects faces with varied poses, angles, lighting, and occlusions, predicting 5 key facial landmarks (eyes, nose, mouth corners).
  - **Recognizer**: OpenCV DNN **SFace** extracts 128-dimensional deep feature representations and matches identities using Cosine Similarity scoring.
- **Dual User Interfaces**:
  - **Desktop GUI (Tkinter/ttk)**: Native desktop application with live camera overlays, photo registration wizard, attendance table, user directory, and statistics.
  - **Web Dashboard (Flask + HTML5/CSS3/JS)**: Clean responsive browser dashboard with live MJPEG camera streaming, REST APIs, and instant enrollment.
- **Smart Attendance Tracking**:
  - Automatic check-in logging with **cooldown suppression** (prevents duplicate logs within 5 minutes).
  - Searchable attendance table with date filtering.
  - One-click **CSV export** for reports and audits.
- **SQLite Database**:
  - Relational schema (`persons`, `face_embeddings`, `attendance_logs`) with foreign key cascade deletion and indexing.
- **Hardware-Resilient Camera Stream**:
  - Threaded asynchronous video grabber that eliminates UI lag.
  - Automatic fallback to animated test mode if no physical webcam is plugged in.

---

## 📁 Project Structure

```
c:\Face Recognition\
├── main.py                     # Unified entry point (supports --gui, --web, --cli)
├── config.py                   # Central settings (thresholds, paths, camera, cooldown)
├── requirements.txt            # Python dependencies
├── run_gui.bat                 # One-click Windows batch launcher for Desktop GUI
├── run_web.bat                 # One-click Windows batch launcher for Web Dashboard
├── core/
│   ├── __init__.py
│   ├── model_downloader.py     # Automatic downloader for YuNet and SFace ONNX models
│   ├── detector.py             # Dual face detector (YuNet & Haar Cascade)
│   ├── recognizer.py           # SFace 128D feature extractor & cosine matching
│   ├── database.py             # SQLite persistence layer
│   ├── attendance.py           # Attendance cooldown & reporting logic
│   └── camera.py               # Asynchronous threaded camera capture
├── gui/
│   ├── __init__.py
│   ├── app.py                  # Main Tkinter Desktop Application
│   └── tabs/
│       ├── live_tab.py         # Real-time stream with detection boxes & attendance HUD
│       ├── register_tab.py     # Face enrollment wizard (live camera snap or file upload)
│       ├── attendance_tab.py   # Historical log viewer & CSV export
│       └── management_tab.py   # Enrolled persons directory & deletion
├── web/
│   ├── __init__.py
│   ├── app.py                  # Flask web server & REST endpoints
│   ├── templates/
│   │   └── index.html          # Responsive Web Dashboard
│   └── static/
│       ├── css/style.css       # Dark-mode styling
│       └── js/main.js          # Web client logic & polling
├── models/                     # Auto-cached ONNX weights & cascades
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
├── data/                       # Local data directory
│   ├── db/face_system.db       # SQLite Database
│   ├── faces/                  # Enrolled face photo snapshots
│   └── exports/                # Exported CSV attendance sheets
└── tests/
    ├── test_database.py        # SQLite CRUD & cascade tests
    ├── test_attendance.py      # Cooldown & CSV export tests
    └── test_recognition.py     # AI model detection & cosine match tests
```

---

## 🚀 How to Run

### Step 1: Open the Project in VS Code
1. Open **Visual Studio Code**.
2. Click **File** > **Open Folder...** (or press `Ctrl + K`, `Ctrl + O`).
3. Select `C:\Face Recognition`.

---

### Step 2: Install Dependencies (If not already installed)
Open the VS Code integrated terminal (`Ctrl + ~`) and run:
```powershell
py -m pip install -r requirements.txt
```

---

### Step 3: Launch the Application

#### Option A: Desktop GUI (Recommended)
Double-click `run_gui.bat` OR run in terminal:
```powershell
py main.py
```
*(or `py main.py --gui`)*

**Features in GUI**:
- **Live Recognition Tab**: View camera stream with green bounding boxes for recognized persons, name and confidence %, FPS counter, and attendance check-in status.
- **Register New Face Tab**: Fill in Name, ID, Department, Role, and either click **Capture from Live Camera** or **Browse Photo from File**. The system validates face quality before saving.
- **Attendance Records Tab**: Filter by date or search by name/ID, with an **Export to CSV** button.
- **Manage Enrolled Persons Tab**: Browse all registered users with photo thumbnails, metadata, and profile deletion.

---

#### Option B: Web Dashboard
Double-click `run_web.bat` OR run in terminal:
```powershell
py main.py --web
```
Open your browser and navigate to:
```
http://127.0.0.1:5000
```

---

#### Option C: Headless / Command-Line Mode
For headless servers or lightweight testing:
```powershell
py main.py --cli
```
Press `q` inside the video window to quit.

---

## ⚙️ Configuration Options (`config.py`)

All thresholds and parameters can be easily adjusted in [config.py](file:///c:/Face%20Recognition/config.py):
- `CAMERA_INDEX`: Camera device index (default `0`).
- `DETECTION_THRESHOLD`: Confidence threshold for face detection (default `0.80`).
- `COSINE_SIMILARITY_THRESHOLD`: Matching threshold for SFace (default `0.363` per official OpenCV benchmark).
- `ATTENDANCE_COOLDOWN_MINUTES`: Cooldown period before the same person can be re-logged (default `5` minutes).

---

## 🧪 Running Automated Tests

Run the complete test suite anytime with:
```powershell
py -m unittest discover tests -v
```
All 8 test suites (Database CRUD, Cascade Deletion, Attendance Cooldown, CSV Export, YuNet Detection, and SFace Cosine Matching) will run and report status.
