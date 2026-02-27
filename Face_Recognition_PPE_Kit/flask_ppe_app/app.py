import atexit
import os
from pathlib import Path

from flask import Flask, Response, jsonify, render_template

from detector import RealTimePPEEngine


def _parse_camera_source(raw_value: str | None):
    if raw_value is None:
        return 0
    try:
        return int(raw_value)
    except ValueError:
        return raw_value


def _resolve_path(env_name: str, default_path: Path) -> Path:
    raw_value = os.getenv(env_name)
    if raw_value:
        return Path(raw_value).expanduser()
    return default_path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

engine = RealTimePPEEngine(
    camera_source=_parse_camera_source(os.getenv("CAM_SOURCE")),
    emp_json_path=_resolve_path("EMP_JSON_PATH", PROJECT_ROOT / "employees.json"),
    weights_path=_resolve_path("PPE_WEIGHTS", PROJECT_ROOT / "newppe.pt"),
    tracker_cfg=_resolve_path("TRACKER_CFG", PROJECT_ROOT / "bytetrack.yaml"),
    face_tolerance=float(os.getenv("FACE_TOLERANCE", "0.6")),
    yolo_conf=float(os.getenv("YOLO_CONF", "0.25")),
)

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(engine.generate_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    return jsonify(engine.get_last_status())


@atexit.register
def _cleanup_camera():
    engine.close()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False, threaded=True)
