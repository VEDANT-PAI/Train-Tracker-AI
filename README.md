# Train Tracker AI

AI-powered railway detection & multi-object tracking (`Ultralytics YOLO26` + `OpenCV`) paired with a desktop **Live Train Schedule & Status** application (`Tkinter` + `IRCTC RapidAPI`).

## What's New in v2.0

- **Upgraded AI Engine**: Migrated from `YOLOv8` to **Ultralytics `YOLO26`** (`yolo26n.pt` by default, with `yolo11n.pt` and `yolov8n.pt` also selectable), featuring faster CPU inference and ByteTrack multi-object tracking.
- **Clean CLI & Headless Support**: `main.py` now parses CLI flags (`--source`, `--model`, `--conf`, `--output`, `--json-out`, `--max-frames`, `--no-show`, `--gui`), fixes EOF crashes, and renders a live telemetry HUD.
- **Refactored Desktop App (`train_tracker.py`)**:
  - Two-tab Tkinter interface: **Live Train Schedule** + **AI Video Tracker**.
  - Removed hardcoded API keys — loads `RAPIDAPI_KEY` securely from `.env` with built-in **Demo Mode** fallback (`12056`, `12951`, `22436`) when no key is set.
  - Non-blocking background network requests, structured station timetable (`ttk.Treeview`), raw JSON toggle, and bundled banner artwork (`assets/rail-banner.jpg`).
- **Automated Tests & Linting**: Includes `pytest` test suite and `ruff` linting + GitHub Actions CI.

## Project Structure

```text
Train-Tracker-AI/
├── main.py                       # CLI video tracker & GUI launcher
├── train_tracker.py              # Desktop GUI entrypoint
├── train_tracker_core/
│   ├── config.py                 # .env & runtime settings
│   ├── irctc_client.py           # IRCTC RapidAPI client + demo fallback
│   ├── vision_tracker.py         # YOLO26 + OpenCV tracking pipeline
│   └── gui.py                    # Two-tab Tkinter desktop UI
├── assets/rail-banner.jpg        # Bundled desktop UI banner
├── tests/                        # Unit tests (pytest)
├── test.mp4                      # Sample railway video clip
├── .env.example                  # Environment variable template
├── pyproject.toml                # Project metadata, ruff & pytest config
└── requirements.txt              # Runtime dependencies
```

## Setup

1. Create and activate a virtual environment (Python 3.10+):
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. *(Optional)* Configure RapidAPI credentials for live IRCTC schedules:
   ```bash
   cp .env.example .env
   # Edit .env and set RAPIDAPI_KEY
   ```

## Usage

### 1. Run AI Video Tracking (CLI)
```bash
# Track trains on test.mp4 using yolo26n.pt (downloads weights automatically on first run)
python main.py

# Export annotated video and JSON telemetry summary headlessly
python main.py --source test.mp4 --model yolo26n.pt --output outputs/tracked.mp4 --json-out outputs/summary.json --no-show
```

### 2. Launch the Desktop GUI
```bash
python train_tracker.py
# or:
python main.py --gui
```

## Development & Tests

```bash
pip install pytest ruff
ruff check .
pytest
```

## License

MIT License
