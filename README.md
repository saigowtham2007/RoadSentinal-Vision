# RoadSentinel Vision

> Human-Centric AI Traffic Enforcement & Kerbside Flow Intelligence

**RoadSentinel Vision** is a modular computer-vision traffic enforcement and kerbside bottleneck analytics workstation. It combines real-time multi-object tracking, polygon-based spatial violation rules, a dwell-weighted congestion heatmap, asynchronous Indian license plate OCR (ALPR), SQLite evidence logging, and automated PDF E-Challan generation.

---

## Core Capabilities

- **Multi-Violation Rule Engine (`detector/violation_engine.py`)**
  - **Helmet Non-Compliance (`NO_HELMET`)**: Flags unhelmeted riders/heads inside the upper expanded motorcycle bounding box across consecutive frames.
  - **Triple Riding (`TRIPLE_RIDING`)**: Detects `>= 3` riders/heads associated with one tracked motorcycle.
  - **Wrong-Side Driving (`WRONG_SIDE`)**: Compares each vehicle's 15-frame displacement vector against calibrated lane vectors using cosine similarity.
  - **Illegal On-Street Parking (`ILLEGAL_PARKING`)**: Monitors bottom-center vehicle dwell duration inside `no_parking_polygons`.
- **Dwell-Weighted Congestion Heatmap (`detector/heatmap.py`)**: Accumulates frame-by-frame occupancy in a `float32` grid weighting stationary vehicles **3.0×** higher than moving traffic (`JET`, `INFERNO`, `TURBO`).
- **Asynchronous Indian ALPR (`alpr/plate_recognizer.py`)**: Background worker queue with Laplacian-variance best-frame sharpness selection, lower-center plate fallback cropping, 2.5× `INTER_CUBIC` + CLAHE + bilateral filtering, and position-aware Indian plate regex validation (`^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$` and `^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$`).
- **Automated E-Challan PDF Generator (`dashboard/challan_generator.py`)**: Generates downloadable A4 PDF enforcement notices embedding vehicle context snapshots, preprocessed plate crops, and statutory fines.
- **Dual Web Interfaces**
  - **Streamlit Cloud / Local Dashboard (`app.py`)**: Warm alabaster & teal spatial UI with guided onboarding, ROI zone overlay previewer, interactive heatmap controls, Plotly analytics, and before/after OCR inspection studio.
  - **FastAPI + HTML5/CSS3/JS Workstation (`web_server.py` + `frontend/`)**: Lightweight REST API and standalone browser workstation.
- **Security Hardening (`security_utils.py`)**: Magic-byte + extension + size-cap upload validation, UUID upload naming, strict `Path.resolve().is_relative_to()` path-traversal guards, parameterized SQLite queries, and HTML escaping.

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| Detection & Tracking | **YOLO11 (`ultralytics`)**, **ByteTrack (`lapx`, `scipy`)** |
| Computer Vision | **OpenCV (`opencv-python-headless`)**, **NumPy (`<2.0.0`)** |
| OCR / ALPR | **EasyOCR**, **CLAHE + Bilateral Preprocessing** |
| Dashboards & APIs | **Streamlit**, **Plotly**, **FastAPI**, **Uvicorn**, **HTML5/CSS3/JS** |
| Storage & Reporting | **SQLite (`storage/database.py`)**, **FPDF2 E-Challan Generator** |

---

## Architecture

```text
RoadSentinel-Vision/
├── .streamlit/
│   └── config.toml                # Warm alabaster & teal Streamlit theme
├── alpr/
│   ├── __init__.py
│   └── plate_recognizer.py        # Sharpness selection, CLAHE, Indian ALPR
├── config/
│   └── zones.json                 # Calibrated polygons, vectors & thresholds
├── dashboard/
│   ├── __init__.py
│   └── challan_generator.py       # FPDF2 E-Challan PDF notice builder
├── data/
│   └── sample_videos/             # Uploaded / sample road feeds (.gitkeep)
├── detector/
│   ├── __init__.py
│   ├── calibrate_zones.py         # OpenCV mouse-callback ROI calibrator
│   ├── heatmap.py                 # 3.0x stationary-weighted heatmap engine
│   └── violation_engine.py        # YOLO11 + ByteTrack + async ALPR rules
├── frontend/
│   ├── index.html                 # Standalone HTML5 workstation UI
│   ├── styles.css
│   └── app.js
├── outputs/
│   └── evidence/                  # Runtime snapshots & SQLite DB (.gitkeep)
├── storage/
│   ├── __init__.py
│   └── database.py                # Thread-safe parameterized SQLite layer
├── .env.example                   # Environment configuration template
├── .gitignore
├── app.py                         # Main Streamlit Cloud entrypoint
├── main_phase1.py                 # CLI runner (Detection + Heatmap)
├── main_phase2.py                 # CLI runner (Detection + Async ALPR + DB)
├── packages.txt                   # Linux system libs for Streamlit Cloud
├── qa_suite.py                    # Unit & security penetration test suite
├── requirements.txt
├── security_utils.py              # Upload validation, path & XSS guards
├── test_phase2.py
├── test_phase3.py
├── web_server.py                  # FastAPI REST server
└── yolo11n.pt                     # YOLO11 Nano weights
```

---

## Local Setup

```bash
git clone https://github.com/<your-username>/RoadSentinal-Vision.git
cd RoadSentinal-Vision

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env  # optional environment overrides
```

### Run Streamlit Dashboard
```bash
python -m streamlit run app.py
```

### Run Standalone FastAPI Workstation
```bash
python -m uvicorn web_server:app --host 127.0.0.1 --port 8000
```
Open `http://localhost:8000`.

### Run Automated QA & Verification Tests
```bash
python qa_suite.py
python test_phase2.py
python test_phase3.py
```

---

## Deploying to Streamlit Community Cloud (`share.streamlit.io`)

1. Push this repository to GitHub (includes `requirements.txt`, `packages.txt`, `.streamlit/config.toml`, and `yolo11n.pt`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your GitHub repository, branch `main`, and set **Main file path** to:
   ```text
   app.py
   ```
4. Deploy — `packages.txt` installs `libgl1` and `libglib2.0-0` automatically for `opencv-python-headless`.
