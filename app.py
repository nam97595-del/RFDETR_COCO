import cv2
from flask import Flask, render_template, Response
import time
import numpy as np 

from rfdetr import RFDETRBase, RFDETRMedium, RFDETRLarge, RFDETRNano, RFDETRSmall # Tùy cấu hình máy chọn model phù hợp
from rfdetr.util.coco_classes import COCO_CLASSES # Import 80 lớp COCO "zin"

# Muốn dùng fine tune thì để true, dùn model train sẵn thì để false
USE_FINETUNED_MODEL = False


# Load các model muốn dùng fine tune/pretrained
if USE_FINETUNED_MODEL:
    print("--- ĐANG TẢI MODEL FINE-TUNE (3.3k ảnh) ---")
    MODEL_PATH = "E:/Computer_Vision/RF_DETR/train_3.3k_img/checkpoint_best_regular.pth" 
    
    # Model này được train bằng Base, nên chúng ta phải tải Base
    model = RFDETRBase(pretrain_weights=MODEL_PATH)
    # Dùng class names TÙY CHỈNH của bạn
    CLASS_NAMES = [
        'Car', 'ambulance', 'army vehicle', 'auto rickshaw', 'bicycle', 'bus', 
        'garbagevan', 'minibus', 'minivan', 'motorbike', 'pickup', 'policecar', 
        'rickshaw', 'scooter', 'suv', 'taxi', 'truck', 'van', 'wheelbarrow'
    ]
    print("Tải model fine-tune thành công!")

else:
    print("--- ĐANG TẢI MODEL 'ZIN' (RFDETR-Medium COCO) ---")
    
    # Dùng model loại train sẵn nào
    # Thì sẽ tự tải checkpoint của model đó
    model = RFDETRNano()
    
    # Dùng class names COCO (80 lớp)
    CLASS_NAMES = COCO_CLASSES
    print("Tải model Medium COCO thành công!")

print(f"Hoạt động với {len(CLASS_NAMES)} classes.")


# --- 2. Khởi tạo Flask và Video File ---
# (Phần còn lại giữ nguyên)
app = Flask(__name__)

VIDEO_PATH = "E:/Computer_Vision/Videos_test/Test_Video_1.mp4" 
video_capture = cv2.VideoCapture(VIDEO_PATH)

try:
    fps = video_capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30 
except:
    fps = 30
    
frame_delay = 1.0 / fps 
print(f"Đang chạy video: {VIDEO_PATH} @ {fps:.2f} FPS")


def draw_detections(frame, detections):
    """
    VI: Hàm trợ giúp để vẽ các phát hiện lên frame
    EN: Helper function to draw detections on a frame
    """
    frame_with_boxes = frame.copy()
    
    if hasattr(detections, 'xyxy') and detections.xyxy is not None:
        for i in range(len(detections.xyxy)):
            # Lấy thông tin
            x1, y1, x2, y2 = detections.xyxy[i].astype(int)
            score = detections.confidence[i]
            class_id = detections.class_id[i]
            
            # ngưỡng 0.3
            if score < 0.3:
                continue
                
            # Lấy tên nhãn
            try:
                # VI: Hàm này sẽ tự động dùng CLASS_NAMES (dù là 19 hay 80 lớp)
                label = CLASS_NAMES[class_id]
            except IndexError:
                label = f"ID: {class_id}" 
            
            text = f"{label}: {score:.2f}"
            
            # Vẽ Box (Màu xanh lá)
            cv2.rectangle(frame_with_boxes, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Vẽ nền cho chữ
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame_with_boxes, (x1, y1 - h - 10), (x1 + w, y1 - 5), (0, 255, 0), -1)
            
            # Vẽ Chữ (Màu đen)
            cv2.putText(frame_with_boxes, text, (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                        
    return frame_with_boxes


def generate_frames():
    """VI: Lấy frame, xử lý, và stream ra ngoài"""
    """EN: Get frame, process it, and stream it"""
    while True:
        frame_start_time = time.time() 
        
        success, frame = video_capture.read()
        
        if not success:
            print("Video kết thúc, đang tua lại...")
            video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue 
        
        # VI: Chạy dự đoán (dùng bất cứ model nào đã được tải)
        detections = model.predict(frame)
        
        # VI: Gọi hàm vẽ
        frame_with_boxes = draw_detections(frame, detections)

        # VI: Mã hóa frame thành JPEG
        ret, buffer = cv2.imencode('.jpg', frame_with_boxes)
        frame_bytes = buffer.tobytes()

        # VI: Stream frame ra ngoài
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        # VI: Giữ tốc độ stream
        elapsed_time = time.time() - frame_start_time
        sleep_time = max(0, frame_delay - elapsed_time)
        time.sleep(sleep_time)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)