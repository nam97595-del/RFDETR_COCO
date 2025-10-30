import cv2
from flask import Flask, render_template, Response
import time
import numpy as np
import supervision as sv  # Phiên bản >= 0.26.1
from rfdetr import RFDETRNano
from rfdetr.util.coco_classes import COCO_CLASSES

# ====== 1. MODEL ======
USE_FINETUNED_MODEL = False

if USE_FINETUNED_MODEL:
    print("--- ĐANG TẢI MODEL FINE-TUNE ---")
    MODEL_PATH = "E:/Computer_Vision/RF_DETR/train_3.3k_img/checkpoint_best_regular.pth"
    model = RFDETRNano(pretrain_weights=MODEL_PATH)
    CLASS_NAMES = [
        'Car', 'ambulance', 'army vehicle', 'auto rickshaw', 'bicycle', 'bus',
        'garbagevan', 'minibus', 'minivan', 'motorbike', 'pickup', 'policecar',
        'rickshaw', 'scooter', 'suv', 'taxi', 'truck', 'van', 'wheelbarrow'
    ]
else:
    print("--- ĐANG TẢI MODEL COCO ---")
    model = RFDETRNano()
    CLASS_NAMES = COCO_CLASSES

print(f"Model hoạt động với {len(CLASS_NAMES)} classes.")

# ====== 2. FLASK + VIDEO ======
app = Flask(__name__)
VIDEO_PATH = "E:/Computer_Vision/Videos_test/Test_Video_2.mp4"
video_capture = cv2.VideoCapture(VIDEO_PATH)

fps = video_capture.get(cv2.CAP_PROP_FPS) or 30
frame_delay = 1.0 / fps
print(f"Video: {VIDEO_PATH} @ {fps:.2f} FPS")

# ====== 3. POLYGON ZONES ======
POLYGON_COORDS = [
    np.array([[119, 378], [533, 371], [520, 485], [32, 491]]),
    np.array([[642, 486], [1086, 476], [1190, 577], [652, 583]])
]

zones = [sv.PolygonZone(polygon=p) for p in POLYGON_COORDS]
COLOR_POLY = sv.Color.RED

#annotators = [sv.PolygonAnnotator(color=sv.Color.RED, thickness=2) for _ in POLYGON_COORDS]

# ====== 4. TRACKER ======
tracker = sv.ByteTrack()

# ====== 5. ĐẾM VÀO/RA ======
track_states = {}  # Lưu trạng thái từng ID trong từng vùng
zone_counts = [{"in": 0, "out": 0} for _ in POLYGON_COORDS]


def is_inside_zone(zone: sv.PolygonZone, detection):
    """Kiểm tra tâm bbox có nằm trong polygon không"""
    x1, y1, x2, y2 = detection
    center_x = int((x1 + x2) / 2)
    center_y = int((y1 + y2) / 2)
    
    # Tạo detection giả chỉ có 1 center để kiểm tra
    fake_detection = sv.Detections(
        xyxy=np.array([[center_x, center_y, center_x, center_y]])
    )
    return zone.trigger(fake_detection)


# ====== 6. VẼ BOX + SỐ ĐẾM ======
box_annotator = sv.BoxAnnotator(thickness=2)


def draw_zone_counts(scene, counts):
    for i, c in enumerate(counts):
        text = f"Zone {i + 1}: IN={c['in']} | OUT={c['out']}"
        sv.draw_text(
            scene=scene,
            text=text,
            text_anchor=sv.Point(50, 50 + i * 40),
            background_color=sv.Color.BLACK,
            text_color=sv.Color.WHITE,
            text_scale=1.0,
        )
    return scene


# ====== 7. STREAM LOOP ======
def generate_frames():
    global tracker, track_states, zone_counts

    while True:
        success, frame = video_capture.read()
        frame_h, frame_w = frame.shape[:2]
        # print("Frame size:", frame_w, frame_h)
        # print("Polygon example:", POLYGON_COORDS[0])

        if not success:
            print("Video kết thúc, đang tua lại...")
            video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            tracker = sv.ByteTrack()
            track_states = {}
            zone_counts = [{"in": 0, "out": 0} for _ in POLYGON_COORDS]
            continue
        
        detections = model.predict(frame)
        tracks = tracker.update_with_detections(detections)

        annotated = frame.copy()
        annotated = box_annotator.annotate(scene=annotated, detections=tracks,)

        # ✅ Vẽ từng polygon bằng đúng annotator tương ứng
        for poly in POLYGON_COORDS:
            annotated = sv.draw_polygon(scene=annotated, polygon=poly, color=COLOR_POLY, thickness=2)

        # Lặp qua từng đối tượng được track
        if hasattr(tracks, "xyxy") and tracks.xyxy is not None:
            for i in range(len(tracks.xyxy)):
                bbox = tracks.xyxy[i]
                track_id = int(tracks.tracker_id[i])

                for zone_idx, zone in enumerate(zones):
                    inside = is_inside_zone(zone, bbox)
                    prev_state = track_states.get(track_id, {}).get(zone_idx, False)

                    # Nếu trước đó ở ngoài, giờ vào => IN++
                    if not prev_state and inside:
                        zone_counts[zone_idx]["in"] += 1
                    # Nếu trước đó ở trong, giờ ra => OUT++
                    elif prev_state and not inside:
                        zone_counts[zone_idx]["out"] += 1

                    # Cập nhật trạng thái
                    if track_id not in track_states:
                        track_states[track_id] = {}
                    track_states[track_id][zone_idx] = inside

        # Vẽ text đếm
        annotated = draw_zone_counts(annotated, zone_counts)

        # Encode và stream
        ret, buffer = cv2.imencode(".jpg", annotated)
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")


# ====== 8. FLASK ROUTES ======
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
