import os
import cv2
from flask import Flask, request, send_file, render_template_string
from flask_ngrok import run_with_ngrok

from yolo_detector import YoloDetector
from tracker import Tracker

UPLOAD_FOLDER = "/content/uploads"
OUTPUT_FOLDER = "/content/processed"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

MODEL_PATH = "models/yolov10m.pt"

# Initialize Flask
app = Flask(__name__)
run_with_ngrok(app)

# Load YOLO + Tracker once
detector = YoloDetector(model_path=MODEL_PATH, confidence=0.2)
tracker = Tracker()

# HTML PAGE
HTML_PAGE = """
<h2>YOLO People Counter</h2>
<form method="POST" action="/upload" enctype="multipart/form-data">
    <label>Select a video file:</label><br><br>
    <input type="file" name="video" accept="video/mp4" required>
    <br><br>
    <button type="submit">Upload</button>
</form>

{% if processed %}
<hr>
<h3>Processing Completed!</h3>
<a href="/download" style="font-size:20px;">⬇ Download Processed Video</a>
{% endif %}
"""

def position_on_side(center_y, line_y):
    return "top" if center_y < line_y else "bottom"


def process_video(input_path, output_path):
    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        print("Error opening video")
        return False

    fps_video = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    line_y = height // 2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps_video, (width, height))

    in_count = 0
    out_count = 0
    last_positions = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detector.detect(frame)
        tracking_ids, boxes = tracker.track(detections, frame)

        cv2.line(frame, (0, line_y), (width, line_y), (255, 255, 0), 2)

        for tracking_id, box in zip(tracking_ids, boxes):
            x1, y1, x2, y2 = map(int, box)
            cx, cy = (x1+x2)//2, (y1+y2)//2

            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,0,255), 2)
            cv2.putText(frame, f"ID: {tracking_id}", (x1, y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            cv2.circle(frame, (cx,cy), 4, (0,255,255), -1)

            current_side = position_on_side(cy, line_y)

            if tracking_id in last_positions:
                prev = last_positions[tracking_id]
                if prev != current_side:
                    if prev == "top" and current_side == "bottom":
                        in_count += 1
                    elif prev == "bottom" and current_side == "top":
                        out_count += 1

            last_positions[tracking_id] = current_side

        cv2.putText(frame, f"IN: {in_count}", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.putText(frame, f"OUT: {out_count}", (20,80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        out.write(frame)

    cap.release()
    out.release()
    return True


@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML_PAGE, processed=False)


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files["video"]
    filename = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filename)

    output_path = os.path.join(OUTPUT_FOLDER, "processed.mp4")
    process_video(filename, output_path)

    return render_template_string(HTML_PAGE, processed=True)


@app.route("/download")
def download():
    output_path = os.path.join(OUTPUT_FOLDER, "processed.mp4")
    return send_file(output_path, as_attachment=True)


app.run()
