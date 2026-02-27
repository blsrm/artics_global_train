# Flask App for `ppeidn.py` Logic

This folder contains a Flask web app that uses the same core logic from `ppeidn.py`:
- face identification from `employees.json`
- PPE + person detection using `newppe.pt`
- ByteTrack tracking
- missing-PPE status per detected person

## Files
- `app.py`: Flask routes and app startup.
- `detector.py`: Real-time detection engine adapted from `ppeidn.py`.
- `templates/index.html`: Live video page (`/`) and JSON status view.

## Install
From the project root:

```powershell
pip install -r requirements.txt
pip install -r flask_ppe_app/requirements.txt
```

## Run
From the project root:

```powershell
python flask_ppe_app/app.py
```

Open:
- `http://127.0.0.1:5000/` for live stream
- `http://127.0.0.1:5000/api/status` for latest detection snapshot

## Optional Environment Variables
- `CAM_SOURCE` (default: `0`)
- `EMP_JSON_PATH` (default: `../employees.json`)
- `PPE_WEIGHTS` (default: `../newppe.pt`)
- `TRACKER_CFG` (default: `../bytetrack.yaml`)
- `FACE_TOLERANCE` (default: `0.6`)
- `YOLO_CONF` (default: `0.25`)
- `PORT` (default: `5000`)
