import json
import threading
import time
from pathlib import Path

import cv2
import face_recognition
import numpy as np
from ultralytics import YOLO


def canonical(label: str) -> str:
    return label.strip().lower().replace(" ", "_").replace("-", "_")


def boxes_overlap(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2):
    return (ax1 < bx2) and (ax2 > bx1) and (ay1 < by2) and (ay2 > by1)


def face_inside_person(face_box, person_box):
    fx1, fy1, fx2, fy2 = face_box
    px1, py1, px2, py2 = person_box
    return fx1 >= px1 and fy1 >= py1 and fx2 <= px2 and fy2 <= py2


class RealTimePPEEngine:
    def __init__(
        self,
        camera_source=0,
        emp_json_path="employees.json",
        weights_path="newppe.pt",
        tracker_cfg="bytetrack.yaml",
        face_tolerance=0.6,
        yolo_conf=0.25,
        timeout_seconds=60,
    ):
        self.camera_source = camera_source
        self.emp_json_path = Path(emp_json_path)
        self.weights_path = Path(weights_path)
        self.tracker_cfg = str(tracker_cfg)
        self.face_tolerance = face_tolerance
        self.yolo_conf = yolo_conf
        self.timeout_seconds = timeout_seconds

        self.lock = threading.Lock()
        self.last_seen = {}
        self.face_tracks = {}
        self.face_id_counter = 1
        self.last_snapshot = {"timestamp": 0, "people": []}

        self.ppe_model = YOLO(str(self.weights_path))
        self.model_names = {i: canonical(n) for i, n in self.ppe_model.names.items()}
        self.person_classes = {n for n in self.model_names.values() if n in {"person", "worker"}}

        all_norm_names = set(self.model_names.values())
        self.absence_ppe = {n for n in all_norm_names if n.startswith("no_")}

        candidate_ppe = {"helmet", "vest", "goggles", "gloves", "safety_boot", "protective_suit"}
        self.required_ppe = {n for n in all_norm_names if n in candidate_ppe}

        self.employees = self._load_employees(self.emp_json_path)

        self.cap = cv2.VideoCapture(self.camera_source)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera source")

    @staticmethod
    def _load_employees(path: Path):
        with open(path, "r", encoding="utf-8") as f:
            employees = json.load(f)
        for meta in employees.values():
            emb = np.asarray(meta["embedding"], dtype=np.float32)
            n = np.linalg.norm(emb)
            meta["embedding"] = emb / (n if n > 1e-12 else 1.0)
        return employees

    def _identify_face(self, enc: np.ndarray):
        best_name, best_dist, best_id = "Unknown", 1e9, "Unknown"
        for emp_id, meta in self.employees.items():
            dist = np.linalg.norm(enc - meta["embedding"])
            if dist < best_dist:
                best_dist, best_name, best_id = dist, meta["name"], emp_id
        if best_dist <= self.face_tolerance:
            return best_name, best_id, best_dist
        return "Unknown", "Unknown", best_dist

    def _process_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_boxes = face_recognition.face_locations(rgb, model="hog")
        face_encs = face_recognition.face_encodings(rgb, face_boxes)
        faces = []

        now = time.time()
        for (top, right, bottom, left), enc in zip(face_boxes, face_encs):
            name, emp_id, _dist = self._identify_face(enc.astype(np.float32))

            if emp_id != "Unknown":
                if emp_id in self.last_seen and (now - self.last_seen[emp_id]) <= self.timeout_seconds:
                    face_track_id = self.face_tracks.get(emp_id)
                    if face_track_id is None:
                        face_track_id = str(self.face_id_counter)
                        self.face_id_counter += 1
                        self.face_tracks[emp_id] = face_track_id
                else:
                    face_track_id = str(self.face_id_counter)
                    self.face_id_counter += 1
                    self.face_tracks[emp_id] = face_track_id
                self.last_seen[emp_id] = now
                faces.append((face_track_id, name, emp_id, (left, top, right, bottom)))
            else:
                faces.append(("Unknown", name, emp_id, (left, top, right, bottom)))

            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            label = f"{name}" if emp_id == "Unknown" else f"{name} ({emp_id})"
            cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        try:
            results = self.ppe_model.track(
                frame,
                conf=self.yolo_conf,
                iou=0.45,
                persist=True,
                stream=False,
                device="cpu",
                tracker=self.tracker_cfg,
            )
        except Exception:
            return frame, []

        person_ppe = {}
        snapshot_people = []

        if not results:
            return frame, snapshot_people

        r = results[0]
        boxes = getattr(r, "boxes", None)
        if boxes is None or boxes.xyxy is None:
            return frame, snapshot_people

        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy() if boxes.cls is not None else np.empty((0,))
        conf = boxes.conf.cpu().numpy() if boxes.conf is not None else np.empty((0,))
        ids = boxes.id.cpu().numpy() if boxes.id is not None else np.array([None] * len(xyxy))

        detections = []
        for i in range(len(xyxy)):
            x1, y1, x2, y2 = map(int, xyxy[i])
            cls_id = int(cls[i])
            raw_label = self.ppe_model.names.get(cls_id, str(cls_id))
            label = self.model_names.get(cls_id, canonical(raw_label))
            score = float(conf[i]) if i < len(conf) else 0.0
            tid = int(ids[i]) if ids[i] is not None else -1

            if label in self.person_classes:
                color = (255, 0, 0)
            elif label in self.required_ppe:
                color = (0, 200, 0)
            elif label in self.absence_ppe:
                color = (0, 0, 255)
            else:
                color = (200, 200, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{raw_label} {score:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            detections.append({"box": (x1, y1, x2, y2), "label": label, "tid": tid})

        for d in detections:
            if d["label"] in self.person_classes:
                px1, py1, px2, py2 = d["box"]
                person_ppe[d["tid"]] = {
                    "name": "Unknown",
                    "emp_id": "Unknown",
                    "ppe_present": set(),
                    "ppe_absent": set(),
                    "box": d["box"],
                }
                for _face_track_id, face_name, emp_id, (fx1, fy1, fx2, fy2) in faces:
                    if face_inside_person((fx1, fy1, fx2, fy2), (px1, py1, px2, py2)):
                        person_ppe[d["tid"]]["name"] = face_name
                        person_ppe[d["tid"]]["emp_id"] = emp_id
                        cv2.putText(frame, face_name, (px1, py2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        break

        for d in detections:
            lab = d["label"]
            if lab in self.required_ppe or lab in self.absence_ppe:
                bx1, by1, bx2, by2 = d["box"]
                for tid, info in person_ppe.items():
                    px1, py1, px2, py2 = info["box"]
                    if boxes_overlap(bx1, by1, bx2, by2, px1, py1, px2, py2):
                        if lab in self.required_ppe:
                            info["ppe_present"].add(lab)
                        if lab in self.absence_ppe:
                            info["ppe_absent"].add(lab)

        for tid, info in person_ppe.items():
            present = sorted(info["ppe_present"])
            missing = set()

            for req in self.required_ppe:
                if (req not in info["ppe_present"]) or (f"no_{req}" in info["ppe_absent"]):
                    missing.add(req)

            if missing:
                x1, y1, _x2, _y2 = info["box"]
                cv2.putText(
                    frame,
                    f"Missing: {', '.join(sorted(missing))}",
                    (x1, max(0, y1 - 30)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            snapshot_people.append(
                {
                    "track_id": tid,
                    "name": info["name"],
                    "emp_id": info["emp_id"],
                    "present": present,
                    "missing": sorted(missing),
                }
            )

        return frame, snapshot_people

    def generate_mjpeg(self):
        while True:
            with self.lock:
                ret, frame = self.cap.read()
                if not ret:
                    frame = None
                else:
                    frame, people = self._process_frame(frame)
                    self.last_snapshot = {"timestamp": int(time.time()), "people": people}

            if frame is None:
                time.sleep(0.05)
                continue

            ok, buf = cv2.imencode(".jpg", frame)
            if not ok:
                continue

            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"

    def get_last_status(self):
        with self.lock:
            people = [dict(person) for person in self.last_snapshot["people"]]
            return {"timestamp": self.last_snapshot["timestamp"], "people": people}

    def close(self):
        with self.lock:
            if self.cap is not None and self.cap.isOpened():
                self.cap.release()
