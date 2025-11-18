# People In–Out Counter Using YOLO & DeepSORT

This project detects and tracks people in a video and counts how many **enter (IN)** and **exit (OUT)** through a defined **virtual line** using **YOLO object detection** and **DeepSORT tracking**.

---

## 🚀 Features

- Detects **person** class using **YOLOv10**
- Tracks individuals frame-by-frame using **DeepSORT**
- Counts movement **across a horizontal line**
- Saves the processed output video with bounding boxes & count overlays
- Works in real-time or on prerecorded videos

---

## 📁 Project Structure

```
├── main.py              # Main execution file (detection + tracking + counting)
├── Step_detect.py       # YOLO model loading and detection logic
├── Step_track.py        # DeepSORT tracker integration
├── models/
│   └── yolov10m.pt      # YOLO model weights
├── input/
│   └── ped.mp4          # Input test video
```

---

## 🔧 Installation & Setup

### 1️⃣ Clone or Download the Project

```bash
git clone <your-repo-url>
cd <project-folder>
```

### 2️⃣ Install Dependencies

```
pip install ultralytics
pip install deep-sort-realtime
pip install opencv-python
```

---

## ▶️ Run the Project

```bash
python main.py
```

### Output
- Processed video is saved as:

```
output_processed.mp4
```

---

## 📌 Logic Summary

1. YOLO detects people in each frame  
2. DeepSORT assigns unique tracking IDs  
3. A defined horizontal line splits frame into **TOP** and **BOTTOM**  
4. When an ID crosses the line → counter updates  
   - **TOP → BOTTOM = IN**
   - **BOTTOM → TOP = OUT**

---

## 🔍 Customization Options

| Parameter | Location | Description |
|----------|------------|--------------|
| Model path | main.py / Step_detect.py | Change YOLO weights |
| Confidence threshold | Step_detect.py | Adjust detection accuracy |
| Counting line position | main.py | Modify vertical location |
| Input/Output video | main.py | Change video source |

---

## 📝 Requirements

- Python 3.8+
- GPU recommended (CPU supported but slower)
- Internet required for first YOLO model download

---

## 📍 Notes

- Works best with overhead or fixed angle CCTV videos
- For multiple entrances, extend logic with multiple lines
- For zone-based analytics, polygon logic can be added

---

## 🙌 Acknowledgements

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [DeepSORT-Realtime](https://github.com/levan92/deep-sort-realtime)
