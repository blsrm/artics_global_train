
# face_ppe_unified.py
import argparse
import cv2
import face_recognition
import json
import numpy as np
from pathlib import Path
from ultralytics import YOLO


# ---------------- CONFIG ----------------
PPE_WEIGHTS = r"newppe.pt"                # your trained YOLO model (.pt)
EMP_JSON_PATH = r"employees.json"         # employee embeddings DB
FACE_TOLERANCE = 0.5                      # face match threshold (lower = stricter)
YOLO_CONF = 0.25                          # detection confidence; lower helps small PPE
IOU = 0.50
DEVICE = "cpu"                            # set to 0 if you have CUDA
TRACKER_CFG = "ultralytics/cfg/trackers/bytetrack.yaml"  # ByteTrack config
SAVE_OUT = None                           # path to save output image in image mode
SHOW = True                               # show output window

# ---------------- HELPERS ----------------
def canonical(label: str) -> str:
    """Normalize class name -> lowercase snake_case."""
    return label.strip().lower().replace(" ", "_").replace("-", "_")

def load_employees(path: str) -> dict:
    """Load employees and unit-normalize their face embeddings."""
    with open(path, "r", encoding="utf-8") as f:
        employees = json.load(f)
    for meta in employees.values():
        emb = np.asarray(meta["embedding"], dtype=np.float32)
        n = np.linalg.norm(emb)
        meta["embedding"] = emb / (n if n > 1e-12 else 1.0)
    return employees

def identify_face(enc: np.ndarray, employees: dict, tol: float = FACE_TOLERANCE):
    """Nearest-embedding match against employees; return (name, emp_id, dist) or Unknown."""
    best_name, best_dist, best_id = "Unknown", 1e9, "Unknown"
    for emp_id, meta in employees.items():
        dist = np.linalg.norm(enc - meta["embedding"])
        if dist < best_dist:
            best_dist, best_name, best_id = dist, meta["name"], emp_id
    return (best_name, best_id, best_dist) if best_dist <= tol else ("Unknown", "Unknown", best_dist)

def boxes_overlap(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2):
    return (ax1 < bx2) and (ax2 > bx1) and (ay1 < by2) and (ay2 > by1)

def face_inside_person(face_box, person_box):
    fx1, fy1, fx2, fy2 = face_box
    px1, py1, px2, py2 = person_box
    return fx1 >= px1 and fy1 >= py1 and fx2 <= px2 and fy2 <= py2

def derive_class_sets(model: YOLO):
    """
    Build normalized names and derive:
      - PERSON_CLASSES: {'person','worker'} if present
      - REQUIRED_PPE: subset of model names in {'helmet','vest','goggles','gloves','safety_boot','protective_suit'}
      - ABSENCE_PPE: any class starting with/containing 'no_*'
    """
    raw_names = model.names
    norm_names = {i: canonical(n) for i, n in raw_names.items()}
    all_norm = set(norm_names.values())

    # persons
    person_classes = {n for n in all_norm if n in {"person", "worker"}}
    if not person_classes:
        person_classes = {"person"}  # default

    # absence
    absence = set()
    for n in all_norm:
        if n.startswith("no_"):
            absence.add(n)
        elif n.startswith("no "):
            absence.add("no_" + canonical(n[3:]))
        elif n.startswith("no-"):
            absence.add("no_" + canonical(n[3:]))

    # required PPE presence classes
    candidate = {"helmet", "vest", "goggles", "gloves", "safety_boot", "protective_suit"}
    required = {n for n in all_norm if n in candidate}

    return norm_names, person_classes, required, absence

# ---------------- SINGLE-IMAGE MODE ----------------
def analyze_image(
    image_path: str,
    weights_path: str = PPE_WEIGHTS,
    employees_path: str = EMP_JSON_PATH,
    conf: float = YOLO_CONF,
    iou: float = IOU,
    device: str = DEVICE,
    save_out: str | None = SAVE_OUT,
    show: bool = SHOW
):
    # Load model + employees
    employees = load_employees(employees_path)
    model = YOLO(weights_path)
    norm_names, person_classes, required_ppe, absence_ppe = derive_class_sets(model)
    print("✅ Model classes:", model.names)
    print("👷 PERSON_CLASSES:", person_classes)
    print("🟢 REQUIRED_PPE:", required_ppe)
    print("🔴 ABSENCE_PPE:", absence_ppe)

    # Read image
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Face detection + embeddings
    face_boxes = face_recognition.face_locations(rgb, model="hog")   # use 'cnn' if you have dlib+CUDA
    face_encs = face_recognition.face_encodings(rgb, face_boxes)

    faces = []  # (name, emp_id, (l,t,r,b), dist)
    for (top, right, bottom, left), enc in zip(face_boxes, face_encs):
        name, emp_id, dist = identify_face(enc.astype(np.float32), employees, FACE_TOLERANCE)
        faces.append((name, emp_id, (left, top, right, bottom), dist))

        # draw face box
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(img, (left, top), (right, bottom), color, 2)
        label = f"{name}" if emp_id == "Unknown" else f"{name} ({emp_id})"
        cv2.putText(img, label, (left, max(0, top - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # YOLO predict (single image)
    res_list = model.predict(source=img, imgsz=640, conf=conf, iou=iou, device=device, verbose=False)
    r = res_list[0]
    xyxy = r.boxes.xyxy.cpu().numpy() if r.boxes.xyxy is not None else np.empty((0, 4))
    cls  = r.boxes.cls.cpu().numpy()  if r.boxes.cls  is not None else np.empty((0,))
    confs = r.boxes.conf.cpu().numpy() if r.boxes.conf is not None else np.empty((0,))

    detections = []  # {"box":(x1,y1,x2,y2), "label":str, "conf":float}
    for i in range(len(xyxy)):
        x1, y1, x2, y2 = map(int, xyxy[i])
        cls_id = int(cls[i])
        raw_label = model.names.get(cls_id, str(cls_id))
        label = norm_names.get(cls_id, canonical(raw_label))
        score = float(confs[i])

        # color by category
        if label in person_classes:
            color = (255, 0, 0)
        elif label in required_ppe:
            color = (0, 200, 0)
        elif label in absence_ppe:
            color = (0, 0, 255)
        else:
            color = (200, 200, 0)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{raw_label} {score:.2f}", (x1, max(0, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        detections.append({"box": (x1, y1, x2, y2), "label": label, "conf": score})

    # Person entries + face association
    persons = []  # {name, emp_id, box, ppe_present:set(), ppe_absent:set()}
    for d in detections:
        if d["label"] in person_classes:
            px1, py1, px2, py2 = d["box"]
            entry = {"name": "Unknown", "emp_id": "Unknown", "box": d["box"],
                     "ppe_present": set(), "ppe_absent": set()}
            for face_name, emp_id, (fx1, fy1, fx2, fy2), _ in faces:
                if face_inside_person((fx1, fy1, fx2, fy2), (px1, py1, px2, py2)):
                    entry["name"] = face_name
                    entry["emp_id"] = emp_id
                    cv2.putText(img, face_name, (px1, min(h - 5, py2 + 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    break
            persons.append(entry)

    # Accumulate PPE per person by overlap
    for d in detections:
        lab = d["label"]
        if lab in required_ppe or lab in absence_ppe:
            bx1, by1, bx2, by2 = d["box"]
            for p in persons:
                px1, py1, px2, py2 = p["box"]
                if boxes_overlap(bx1, by1, bx2, by2, px1, py1, px2, py2):
                    if lab in required_ppe:
                        p["ppe_present"].add(lab)
                    if lab in absence_ppe:
                        p["ppe_absent"].add(lab)

    # Compute missing PPE per person + overlay
    summary = []
    for p in persons:
        present = sorted(list(p["ppe_present"]))
        missing = set()
        for req in required_ppe:
            if (req not in p["ppe_present"]) or (f"no_{req}" in p["ppe_absent"]):
                missing.add(req)

        x1, y1, x2, y2 = p["box"]
        if missing:
            msg = f"Missing: {', '.join(sorted(missing))}"
            cv2.putText(img, msg, (x1, max(0, y1 - 28)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            print(f"⚠️ Violation: {p['name']} ({p['emp_id']}) missing {', '.join(sorted(missing))} | present: {', '.join(present) or 'none'}")
        else:
            ok_msg = f"PPE OK: {', '.join(present) or 'none'}"
            cv2.putText(img, ok_msg, (x1, max(0, y1 - 28)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
            print(f"✅ PPE OK: {p['name']} ({p['emp_id']}) | present: {', '.join(present) or 'none'}")

        summary.append({
            "name": p["name"],
            "emp_id": p["emp_id"],
            "present": present,
            "absent_flags": sorted(list(p["ppe_absent"])),
            "missing_required": sorted(list(missing)),
            "box": p["box"]
        })

    # Save/show result
    if save_out:
        cv2.imwrite(str(save_out), img)
        print(f"💾 Saved annotated image to: {save_out}")
    if show:
        disp = cv2.resize(img, (0, 0), fx=1.25, fy=1.25)
        cv2.imshow("Face + PPE (image)", disp)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return summary

# ---------------- STREAM/WEBCAM MODE WITH TRACK ----------------
def run_stream(
    source: str | int,
    weights_path: str = PPE_WEIGHTS,
    employees_path: str = EMP_JSON_PATH,
    conf: float = YOLO_CONF,
    iou: float = IOU,
    device: str = DEVICE,
    tracker_cfg: str = TRACKER_CFG
):
    employees = load_employees(employees_path)
    model = YOLO(weights_path)
    norm_names, person_classes, required_ppe, absence_ppe = derive_class_sets(model)
    print("✅ Model classes:", model.names)
    print("👷 PERSON_CLASSES:", person_classes)
    print("🟢 REQUIRED_PPE:", required_ppe)
    print("🔴 ABSENCE_PPE:", absence_ppe)

    # open source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"❌ Cannot open source: {source}")
    print("🎥 Running stream... Press 'q' to quit")

    # Optionally track only persons (IDs more stable)
    person_cls_ids = [i for i, n in norm_names.items() if n in person_classes]

    while True:
        ok, frame = cap.read()
        if not ok:
            print("❌ Failed to read frame")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # face detection + encodings
        face_boxes = face_recognition.face_locations(rgb, model="hog")
        face_encs = face_recognition.face_encodings(rgb, face_boxes)

        faces = []
        for (top, right, bottom, left), enc in zip(face_boxes, face_encs):
            name, emp_id, dist = identify_face(enc.astype(np.float32), employees, FACE_TOLERANCE)
            faces.append((name, emp_id, (left, top, right, bottom), dist))

            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            label = f"{name}" if emp_id == "Unknown" else f"{name} ({emp_id})"
            cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # YOLO track with ByteTrack
        try:
            results = model.track(
                frame,
                conf=conf,
                iou=iou,
                persist=True,            # keep tracker state between frames
                stream=False,
                device=device,
                tracker=tracker_cfg,
                classes=person_cls_ids   # optional: track only persons for ID stability
            )
        except Exception as e:
            print(f"❌ track error: {e}")
            results = []

        person_ppe = {}  # tid -> {name, emp_id, ppe_present, ppe_absent, box}

        if results:
            r = results[0]
            xyxy = r.boxes.xyxy.cpu().numpy() if r.boxes.xyxy is not None else np.empty((0,4))
            cls  = r.boxes.cls.cpu().numpy()  if r.boxes.cls  is not None else np.empty((0,))
            confs = r.boxes.conf.cpu().numpy() if r.boxes.conf is not None else np.empty((0,))
            ids  = r.boxes.id.cpu().numpy()   if r.boxes.id   is not None else np.array([None]*len(xyxy))

            detections = []
            for i in range(len(xyxy)):
                x1, y1, x2, y2 = map(int, xyxy[i])
                cls_id = int(cls[i])
                raw_label = model.names.get(cls_id, str(cls_id))
                label = norm_names.get(cls_id, canonical(raw_label))
                score = float(confs[i])
                tid = int(ids[i]) if ids[i] is not None else -1

                # color coding
                if label in person_classes:
                    color = (255, 0, 0)
                elif label in required_ppe:
                    color = (0, 200, 0)
                elif label in absence_ppe:
                    color = (0, 0, 255)
                else:
                    color = (200, 200, 0)

                # draw detection
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{raw_label} {score:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # draw track id banner for persons
                if label in person_classes:
                    tid_str = f"ID: {tid}" if tid != -1 else "ID: N/A"
                    (tw, th), _ = cv2.getTextSize(tid_str, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(frame, (x1, y1 - 28), (x1 + tw + 8, y1 - 10), (0, 0, 0), -1)
                    cv2.putText(frame, tid_str, (x1 + 4, y1 - 14),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                detections.append({"box": (x1, y1, x2, y2), "label": label, "tid": tid, "conf": score})

            # person entries + face association
            for d in detections:
                if d["label"] in person_classes:
                    px1, py1, px2, py2 = d["box"]
                    person_ppe[d["tid"]] = {"name": "Unknown", "emp_id": "Unknown",
                                            "ppe_present": set(), "ppe_absent": set(), "box": d["box"]}

                    for face_name, emp_id, (fx1, fy1, fx2, fy2), _ in faces:
                        if face_inside_person((fx1, fy1, fx2, fy2), (px1, py1, px2, py2)):
                            person_ppe[d["tid"]]["name"] = face_name
                            person_ppe[d["tid"]]["emp_id"] = emp_id
                            cv2.putText(frame, face_name, (px1, py2 + 20),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                            break

            # accumulate PPE per person
            for d in detections:
                lab = d["label"]
                if lab in required_ppe or lab in absence_ppe:
                    bx1, by1, bx2, by2 = d["box"]
                    for tid, info in person_ppe.items():
                        px1, py1, px2, py2 = info["box"]
                        if boxes_overlap(bx1, by1, bx2, by2, px1, py1, px2, py2):
                            if lab in required_ppe:
                                info["ppe_present"].add(lab)
                            if lab in absence_ppe:
                                info["ppe_absent"].add(lab)

            # report PPE status
            for tid, info in person_ppe.items():
                name = info["name"]
                emp_id = info["emp_id"]
                present = sorted(list(info["ppe_present"]))

                missing = set()
                for req in required_ppe:
                    if (req not in info["ppe_present"]) or (f"no_{req}" in info["ppe_absent"]):
                        missing.add(req)

                x1, y1, x2, y2 = info["box"]
                if missing:
                    msg = f"Missing: {', '.join(sorted(missing))}"
                    cv2.putText(frame, msg, (x1, max(0, y1 - 30)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    print(f"⚠️ Violation: {name} ({emp_id}) missing: {', '.join(sorted(missing))} | present: {', '.join(present) or 'none'}")
                else:
                    print(f"✅ PPE OK: {name} ({emp_id}) | present: {', '.join(present) or 'none'}")

        # show frame
        disp = cv2.resize(frame, (0, 0), fx=1.25, fy=1.25)
        cv2.imshow("Face + PPE + ByteTrack (stream)", disp)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("✅ Stream stopped cleanly")

# ---------------- CLI ----------------
def main():
    parser = argparse.ArgumentParser("Face + PPE unified")
    parser.add_argument("--source", type=str, default=None,
                        help="Path to image/video, RTSP URL, or '0' for webcam. If omitted, image mode requires --image.")
    parser.add_argument("--image", type=str, default=None, help="Explicit single image path")
    parser.add_argument("--save", type=str, default=None, help="Save annotated output (image mode)")
    parser.add_argument("--device", type=str, default=DEVICE, help="cpu or CUDA device index (e.g., 0)")
    parser.add_argument("--conf", type=float, default=YOLO_CONF, help="confidence threshold")
    parser.add_argument("--iou", type=float, default=IOU, help="NMS IoU threshold")
    args = parser.parse_args()

    # Switch mode: if a numeric source or video → stream mode; image path → image mode
    if args.image:
        summary = analyze_image(
            image_path=args.image,
            weights_path=PPE_WEIGHTS,
            employees_path=EMP_JSON_PATH,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            save_out=args.save,
            show=True
        )
        print("\n--- Summary ---")
        for row in summary:
            print(row)
        return

    # If source provided, decide type
    if args.source is not None:
        src = args.source
        # webcam index if "0", "1", etc.
        if src.isdigit():
            src = int(src)
        run_stream(
            source=src,
            weights_path=PPE_WEIGHTS,
            employees_path=EMP_JSON_PATH,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            tracker_cfg=TRACKER_CFG
        )
        return

    print("ℹ️ Usage examples:")
    print("  Image mode:  python face_ppe_unified.py --image D:/path/to/image.jpg --save annotated.jpg")
    print("  Webcam:      python face_ppe_unified.py --source 0")
    print("  Video file:  python face_ppe_unified.py --source D:/path/to/video.mp4")

if __name__ == "__main__":
    main()
