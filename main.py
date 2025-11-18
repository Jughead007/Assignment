import cv2
import time
from Step_detect import YoloDetector
from Step_track import Tracker
from google.colab.patches import cv2_imshow

MODEL_PATH = "models/yolov10m.pt"
VIDEO_PATH = "input/ped.mp4"
OUTPUT_PATH = "output_processed.mp4"

# ================================
# Helper: detect crossing
# ================================
def position_on_side(center_y, line_y):
    return "top" if center_y < line_y else "bottom"


def main():
    detector = YoloDetector(model_path=MODEL_PATH, confidence=0.2)
    tracker = Tracker()

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("Error: Unable to open video.")
        return

    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps_video, (width, height))

    # Counting line (horizontal center line)
    line_y = height // 2

    # Counters
    in_count = 0
    out_count = 0

    # Store last known positions of each ID
    last_positions = {}   # {id: "top" / "bottom"}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detector.detect(frame)
        tracking_ids, boxes = tracker.track(detections, frame)

        # Draw counting line
        cv2.line(frame, (0, line_y), (width, line_y), (255, 255, 0), 2)

        for tracking_id, box in zip(tracking_ids, boxes):
            x1, y1, x2, y2 = map(int, box)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # Draw object box and ID
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f"ID: {tracking_id}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

            current_side = position_on_side(cy, line_y)

            # Check crossing
            if tracking_id in last_positions:
                previous_side = last_positions[tracking_id]

                if previous_side != current_side:
                    if previous_side == "top" and current_side == "bottom":
                        in_count += 1
                        print(f"ID {tracking_id} entered ↓ (IN)")
                    elif previous_side == "bottom" and current_side == "top":
                        out_count += 1
                        print(f"ID {tracking_id} exited ↑ (OUT)")

            # Update last position
            last_positions[tracking_id] = current_side

        # Display counts
        cv2.putText(frame, f"IN : {in_count}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"OUT : {out_count}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        out.write(frame)
        #cv2_imshow(frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Done! Saved: {OUTPUT_PATH}")
    print(f"Final Counts → IN: {in_count}, OUT: {out_count}")


if __name__ == "__main__":
    main()
