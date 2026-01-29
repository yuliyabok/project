import os
import json
from json import JSONDecodeError
from datetime import datetime
import cv2
import numpy as np
from ultralytics import YOLO
from roi_config import BUS_LANE_POLYGON

LOCAL_MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "yolov8n.pt")
DEFAULT_MODEL_NAME = "yolov8n.pt"

_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is None:
        model_path = LOCAL_MODEL_PATH
        if not (os.path.exists(model_path) and os.path.getsize(model_path) > 0):
            model_path = DEFAULT_MODEL_NAME
        _MODEL = YOLO(model_path)
    return _MODEL


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    a_area = (ax2 - ax1) * (ay2 - ay1)
    b_area = (bx2 - bx1) * (by2 - by1)
    union = a_area + b_area - inter
    return inter / union if union > 0 else 0.0


def _nms(boxes, confs, iou_thresh=0.5):
    idxs = sorted(range(len(boxes)), key=lambda i: confs[i], reverse=True)
    keep = []
    while idxs:
        i = idxs.pop(0)
        keep.append(i)
        idxs = [j for j in idxs if _iou(boxes[i], boxes[j]) < iou_thresh]
    return keep


HISTORY_PATH = os.path.join(os.path.dirname(__file__), "history.json")
os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
if not os.path.exists(HISTORY_PATH):
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump([], f, ensure_ascii=False, indent=2)


def _resolve_polygon(polygon, img):
    if polygon is None or len(polygon) < 3:
        h, w = img.shape[:2]
        return [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]
    return polygon


def _draw_detections(img, r, model, polygon, iou_thresh=0.5):
    detections = []
    in_buslane_count = 0

    if hasattr(r, "boxes") and r.boxes is not None and len(r.boxes) > 0:
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy()

        filtered_boxes = []
        filtered_confs = []
        for (box, conf, cls) in zip(xyxy, confs, classes):
            cls = int(cls)
            if model.names.get(cls) != "motorcycle":
                continue
            filtered_boxes.append([int(x) for x in box])
            filtered_confs.append(float(conf))

        if filtered_boxes:
            keep = _nms(filtered_boxes, filtered_confs, iou_thresh=iou_thresh)
            for i in keep:
                x1, y1, x2, y2 = filtered_boxes[i]
                conf = filtered_confs[i]
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                poly = _resolve_polygon(polygon, img)
                inside = cv2.pointPolygonTest(np.array(poly, dtype=np.int32), (cx, cy), False) >= 0

                detections.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "conf": float(conf),
                    "center": [cx, cy],
                    "in_buslane": bool(inside),
                })

               
                if inside:
                    color = (0, 0, 255)  # красный
                    label = f"MOTORCYCLE {conf * 100:.1f}%"
                    in_buslane_count += 1
                else:
                    color = (255, 165, 0)  
                    label = f"motorcycle {conf * 100:.1f}%"

                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                cv2.circle(img, (cx, cy), 3, color, -1)
                cv2.putText(img, label, (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    poly = _resolve_polygon(polygon, img)
    contour = np.array(poly, dtype=np.int32)
    cv2.polylines(img, [contour], isClosed=True, color=(0, 255, 0), thickness=2)

    return detections, in_buslane_count


def detect_image_and_check_buslane(img_path, conf_threshold=0.4, out_path=None, polygon=None):
    model = _get_model()
    results = model(img_path, conf=conf_threshold)
    r = results[0]

    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)

    detections, in_buslane_count = _draw_detections(img, r, model, polygon)

    if out_path is None:
        out_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "static", "result.jpg")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, img)

    polygon_used = _resolve_polygon(polygon, img)
    h, w = img.shape[:2]
    stats = {
        "total_motorcycles": len(detections),
        "in_buslane": in_buslane_count,
        "violation": in_buslane_count > 0,
        "detections": detections,
        "polygon": polygon_used,
        "image_width": w,
        "image_height": h,
        "image_name": os.path.basename(img_path),
    }

    entry = {
        "timestamp": datetime.now().isoformat(),
        "image": os.path.basename(img_path),
        "stats": stats,
    }
    with open(HISTORY_PATH, "r+", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except JSONDecodeError:
            data = []
        data.append(entry)
        f.seek(0)
        f.truncate()
        json.dump(data, f, ensure_ascii=False, indent=2)

    return out_path, stats


def detect_video_and_check_buslane(video_path, conf_threshold=0.25, frame_stride=1, out_path=None, polygon=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if out_path is None:
        out_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "static", "result.mp4")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    model = _get_model()
    total_frames = 0

   
    tracks = []  # {bbox, last_seen, in_buslane_ever}
    track_ttl = 10
    match_iou = 0.5

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        total_frames += 1

        detections = []
        if frame_stride <= 1 or total_frames % frame_stride == 0:
            results = model(frame, conf=conf_threshold, verbose=False)
            r = results[0]
            detections, _ = _draw_detections(frame, r, model, polygon)
        else:
            poly = _resolve_polygon(BUS_LANE_POLYGON, frame)
            contour = np.array(poly, dtype=np.int32)
            cv2.polylines(frame, [contour], isClosed=True, color=(0, 255, 0), thickness=2)

      
        for det in detections:
            bbox = det["bbox"]
            best_iou = 0.0
            best_idx = -1
            for i, tr in enumerate(tracks):
                iou = _iou(bbox, tr["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i
            if best_iou >= match_iou and best_idx >= 0:
                tracks[best_idx]["bbox"] = bbox
                tracks[best_idx]["last_seen"] = total_frames
                if det["in_buslane"]:
                    tracks[best_idx]["in_buslane_ever"] = True
            else:
                tracks.append({
                    "bbox": bbox,
                    "last_seen": total_frames,
                    "in_buslane_ever": bool(det["in_buslane"]),
                })


        tracks = [t for t in tracks if total_frames - t["last_seen"] <= track_ttl]

        writer.write(frame)

    cap.release()
    writer.release()

    total_motorcycles = len(tracks)
    in_buslane_total = sum(1 for t in tracks if t["in_buslane_ever"])

    stats = {
        "total_frames": total_frames,
        "total_motorcycles": total_motorcycles,
        "in_buslane": in_buslane_total,
        "violation": in_buslane_total > 0,
    }

    entry = {
        "timestamp": datetime.now().isoformat(),
        "image": os.path.basename(video_path),
        "stats": stats,
    }
    with open(HISTORY_PATH, "r+", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except JSONDecodeError:
            data = []
        data.append(entry)
        f.seek(0)
        f.truncate()
        json.dump(data, f, ensure_ascii=False, indent=2)

    return out_path, stats
