
import cv2, json, time
import numpy as np
import face_recognition
from ultralytics import YOLO

# ---------------- CONFIG ----------------
CAM_SOURCE = 0
EMP_JSON_PATH = "employees.json"
FACE_TOLERANCE = 0.6

# Lower conf helps recall for small PPE items; tune per your metrics
YOLO_CONF = 0.25
TRACKER_CFG = "ultralytics/cfg/trackers/bytetrack.yaml"  # shipped with ultralytics

# ---------------- LABEL NORMALIZATION ----------------
def canonical(label: str) -> str:
    return label.strip().lower().replace(" ", "_").replace("-", "_")

# ---------------- INIT YOLO (LOAD YOUR NEW MODEL) ----------------
# Use raw string or forward slashes to avoid invalid escape '\y' warnings
PPE_WEIGHTS = r"newppe.pt"  # <-- your new trained model
ppe_model = YOLO(PPE_WEIGHTS)
print("✅ PPE YOLO model loaded")
print("🔤 Classes from model:", ppe_model.names)

# Build normalized class-name lookup
MODEL_NAMES = {i: canonical(n) for i, n in ppe_model.names.items()}

# Person classes (support either 'person' or 'worker' etc.)
PERSON_CLASSES = {n for n in MODEL_NAMES.values() if n in {"person", "worker"}}
PERSON_CLASS_NAME = "person" if "person" in PERSON_CLASSES else (PERSON_CLASSES.pop() if PERSON_CLASSES else "person")

# Derive presence PPE (objects) and explicit absence PPE from model names
ALL_NORM_NAMES = set(MODEL_NAMES.values())

ABSENCE_PPE = {
    # any class starting with 'no_' or containing 'no ' or 'no-'
    ("no_" + n.split("no_")[-1])  # normalize to 'no_xxx'
    for n in ALL_NORM_NAMES
    if n.startswith("no_") or n.startswith("no ") or ("no-" in n)
}

# Define the PPE items you consider "required" (subset present in your model)
CANDIDATE_PPE = {"helmet", "vest", "goggles", "gloves", "safety_boot", "protective_suit"}
REQUIRED_PPE = {n for n in ALL_NORM_NAMES if n in CANDIDATE_PPE}

print("👷 PERSON_CLASSES:", PERSON_CLASSES or {PERSON_CLASS_NAME})
print("🟢 REQUIRED_PPE:", REQUIRED_PPE)
print("🔴 ABSENCE_PPE:", ABSENCE_PPE)

# ---------------- LOAD EMPLOYEES ----------------
def load_employees(path):
    with open(path, "r", encoding="utf-8") as f:
        employees = json.load(f)
    for meta in employees.values():
        emb = np.asarray(meta["embedding"], dtype=np.float32)
        n = np.linalg.norm(emb)
        meta["embedding"] = emb / (n if n > 1e-12 else 1.0)
    return employees

employees = load_employees(EMP_JSON_PATH)

# ---------------- FACE RECOGNITION ----------------
def identify_face(enc: np.ndarray):
    best_name, best_dist, best_id = "Unknown", 1e9, "Unknown"
    for emp_id, meta in employees.items():
        dist = np.linalg.norm(enc - meta["embedding"])
        if dist < best_dist:
            best_dist, best_name, best_id = dist, meta["name"], emp_id
    return (best_name, best_id, best_dist) if best_dist <= FACE_TOLERANCE else ("Unknown", "Unknown", best_dist)

# ---------------- HELPERS ----------------
def boxes_overlap(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2):
    return (ax1 < bx2) and (ax2 > bx1) and (ay1 < by2) and (ay2 > by1)

def face_inside_person(face_box, person_box):
    fx1, fy1, fx2, fy2 = face_box
    px1, py1, px2, py2 = person_box
    return fx1 >= px1 and fy1 >= py1 and fx2 <= px2 and fy2 <= py2

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(CAM_SOURCE)
if not cap.isOpened():
    raise RuntimeError("❌ Cannot open camera")
print("🎥 Running... Press 'q' to quit")

# ---------------- FACE TRACK STATE ----------------
last_seen = {}
face_tracks = {}
FACE_ID_COUNTER = 1
TIMEOUT = 60  # seconds

# ---------------- MAIN LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to read frame")
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ---------- FACE DETECTION ----------
    face_boxes = face_recognition.face_locations(rgb, model="hog")  # 'cnn' if you need accuracy & have GPU
    face_encs = face_recognition.face_encodings(rgb, face_boxes)
    faces = []  # (track_id or 'Unknown', name, emp_id, (l,t,r,b), enc)

    now = time.time()
    for (top, right, bottom, left), enc in zip(face_boxes, face_encs):
        name, emp_id, dist = identify_face(enc.astype(np.float32))

        if emp_id != "Unknown":
            if emp_id in last_seen and (now - last_seen[emp_id]) <= TIMEOUT:
                face_track_id = face_tracks.get(emp_id)
                if face_track_id is None:
                    face_track_id = str(FACE_ID_COUNTER); FACE_ID_COUNTER += 1
                    face_tracks[emp_id] = face_track_id
            else:
                face_track_id = str(FACE_ID_COUNTER); FACE_ID_COUNTER += 1
                face_tracks[emp_id] = face_track_id
            last_seen[emp_id] = now
            faces.append((face_track_id, name, emp_id, (left, top, right, bottom), enc))
        else:
            faces.append(("Unknown", name, emp_id, (left, top, right, bottom), enc))

        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        label = f"{name}" if emp_id == "Unknown" else f"{name} ({emp_id})"
        cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # ---------- YOLO BYTETrack ----------
    try:
        results = ppe_model.track(
            frame,
            conf=YOLO_CONF,
            iou=0.45,
            persist=True,
            stream=False,
            device="cpu",     # set to 0 if you enable CUDA
            tracker=TRACKER_CFG
        )
    except Exception as e:
        print(f"❌ YOLO track error: {e}")
        results = []

    person_ppe = {}  # tid -> {name, emp_id, ppe_present, ppe_absent, box}

    if results:
        r = results[0]
        names = MODEL_NAMES  # normalized names from model (instead of r.names raw)
        xyxy = r.boxes.xyxy.cpu().numpy() if r.boxes.xyxy is not None else np.empty((0,4))
        cls  = r.boxes.cls.cpu().numpy()  if r.boxes.cls  is not None else np.empty((0,))
        conf = r.boxes.conf.cpu().numpy() if r.boxes.conf is not None else np.empty((0,))
        ids  = r.boxes.id.cpu().numpy()   if r.boxes.id   is not None else np.array([None]*len(xyxy))

        detections = []
        for i in range(len(xyxy)):
            x1, y1, x2, y2 = map(int, xyxy[i])
            cls_id = int(cls[i])
            raw_label = ppe_model.names.get(cls_id, str(cls_id))  # original label
            label = names.get(cls_id, canonical(raw_label))       # normalized label
            score = float(conf[i])
            tid = int(ids[i]) if ids[i] is not None else -1

            # color coding
            if label in PERSON_CLASSES:
                color = (255, 0, 0)
            elif label in REQUIRED_PPE:
                color = (0, 200, 0)
            elif label in ABSENCE_PPE:
                color = (0, 0, 255)
            else:
                color = (200, 200, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            txt = f"{raw_label} {score:.2f}"
            cv2.putText(frame, txt, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            detections.append({"box": (x1, y1, x2, y2), "label": label, "tid": tid, "conf": score})

        # person entries + face association
        for d in detections:
            if d["label"] in PERSON_CLASSES:
                px1, py1, px2, py2 = d["box"]
                person_ppe[d["tid"]] = {"name": "Unknown", "emp_id": "Unknown",
                                        "ppe_present": set(), "ppe_absent": set(), "box": d["box"]}

                # associate face inside person
                for face_track_id, face_name, emp_id, (fx1, fy1, fx2, fy2), _ in faces:
                    if face_inside_person((fx1, fy1, fx2, fy2), (px1, py1, px2, py2)):
                        person_ppe[d["tid"]]["name"] = face_name
                        person_ppe[d["tid"]]["emp_id"] = emp_id
                        cv2.putText(frame, face_name, (px1, py2 + 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        break

        # accumulate PPE per person by overlap
        for d in detections:
            lab = d["label"]
            if lab in REQUIRED_PPE or lab in ABSENCE_PPE:
                bx1, by1, bx2, by2 = d["box"]
                for tid, info in person_ppe.items():
                    px1, py1, px2, py2 = info["box"]
                    if boxes_overlap(bx1, by1, bx2, by2, px1, py1, px2, py2):
                        if lab in REQUIRED_PPE:
                            info["ppe_present"].add(lab)
                        if lab in ABSENCE_PPE:
                            info["ppe_absent"].add(lab)

        # report PPE status (absence overrides presence)
        for tid, info in person_ppe.items():
            name = info["name"]
            emp_id = info["emp_id"]
            present = sorted(list(info["ppe_present"]))

            missing = set()
            for req in REQUIRED_PPE:
                if (req not in info["ppe_present"]) or (f"no_{req}" in info["ppe_absent"]):
                    missing.add(req)

            if missing:
                x1, y1, x2, y2 = info["box"]
                cv2.putText(frame, f"Missing: {', '.join(sorted(missing))}",
                            (x1, max(0, y1 - 30)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                print(f"⚠️ Violation: {name} ({emp_id}) missing: {', '.join(sorted(missing))} | present: {', '.join(present) or 'none'}")
            else:
                print(f"✅ PPE OK: {name} ({emp_id}) | present: {', '.join(present) or 'none'}")

    # ---------- DISPLAY ----------
    resized_frame = cv2.resize(frame, (0, 0), fx=1.25, fy=1.25)
    cv2.imshow("Face + PPE + ByteTrack", resized_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ---------- CLEANUP ----------
cap.release()
cv2.destroyAllWindows()
print("✅ Stopped cleanly")
