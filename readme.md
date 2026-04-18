# 🚀 YOLOv8 + DeepSORT Multi-Object Tracking (Real-Time)

<div align="center" style="margin-bottom:20px;">
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-blue" />
  <img src="https://img.shields.io/badge/Tracking-DeepSORT-green" />
  <img src="https://img.shields.io/badge/GPU-Tesla%20T4-orange" />
  <img src="https://img.shields.io/badge/Framework-PyTorch-red" />
</div>

<div style="line-height:1.8; font-size:15px;">

<b>YOLOv8 + DeepSORT Multi-Object Tracking</b> is a Computer Vision system designed to perform <b>real-time object detection</b> and <b>multi-object tracking</b>. The system uses <b>YOLOv8 (Ultralytics)</b> to detect objects in each video frame and <b>DeepSORT</b> to assign unique IDs and track objects consistently across frames. The entire pipeline is optimized to run on GPU (<b>Tesla T4 with CUDA</b>) for real-time performance.

<br><br>

<b>🎯 Objectives:</b>
<ul>
<li>Perform real-time object detection (person, car, bicycle, etc.)</li>
<li>Track multiple objects simultaneously</li>
<li>Maintain consistent identities across frames</li>
<li>Optimize performance using GPU (Colab Tesla T4)</li>
<li>Generate annotated output video</li>
</ul>

<br>

<b>🧠 System Pipeline:</b>
<div style="background:#0f172a; color:#e2e8f0; padding:12px; border-radius:8px; font-family:monospace;">
Input Video → YOLOv8 Detection → Bounding Boxes → DeepSORT Tracking → Assign IDs → Output Video
</div>

<br>

<b>⚙️ Installation:</b>
<pre>
pip install ultralytics deep-sort-realtime opencv-python-headless yt-dlp
</pre>

<b>🖥️ Hardware Configuration:</b>
<table>
<tr><td>GPU</td><td>Tesla T4</td></tr>
<tr><td>CUDA</td><td>13.0</td></tr>
<tr><td>VRAM</td><td>15GB</td></tr>
<tr><td>Framework</td><td>PyTorch</td></tr>
</table>

<br>

<b>📂 Project Structure:</b>
<pre>
.
├── videos/
│   └── test.mp4
├── output.mp4
├── yolov8n.pt
├── notebook.ipynb
└── README.md
</pre>

<br>

<b>▶️ Usage:</b>

<b>1. Download sample video:</b>
<pre>
mkdir videos
wget -O videos/test.mp4 https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4
</pre>

<b>2. Full Source Code:</b>

<pre>
import cv2
import torch
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = YOLO("yolov8n.pt")
model.to(device)

tracker = DeepSort(
    max_age=80,
    n_init=3,
    max_cosine_distance=0.25,
    nn_budget=100
)

cap = cv2.VideoCapture("videos/test.mp4")
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("output.mp4", fourcc, 30, (640, 480))

frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(
        source=frame,
        conf=0.35,
        imgsz=640,
        device=device
    )

    detections = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            conf = float(box.conf[0])
            cls = int(box.cls[0])

            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, cls))

    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        l, t, w, h = map(int, track.to_ltrb())

        cv2.rectangle(frame, (l, t), (l+w, t+h), (0,255,0), 2)
        cv2.putText(frame, f'ID {track_id}', (l, t-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    out.write(frame)

    frame_count += 1
    if frame_count % 30 == 0:
        print(f"Processed: {frame_count}")

cap.release()
out.release()

print("Done! Saved: output.mp4")
</pre>

<br>

<b>📊 Results:</b>
<ul>
<li>~630 frames processed</li>
<li>Running on CUDA (GPU)</li>
<li>Output: output.mp4</li>
<li>Near real-time performance</li>
</ul>

<br>

<b>📈 Performance:</b>
<table>
<tr><td>Model</td><td>YOLOv8n</td></tr>
<tr><td>Confidence</td><td>0.35</td></tr>
<tr><td>Resolution</td><td>640</td></tr>
<tr><td>Speed</td><td>Real-time</td></tr>
</table>

<br>

<b>🧪 Key Parameters:</b>
<ul>
<li><b>YOLO:</b> conf, imgsz, device</li>
<li><b>DeepSORT:</b> max_age, n_init, max_cosine_distance, nn_budget</li>
</ul>

<br>

<b>🚀 Advantages:</b>
<ul>
<li>Lightweight and fast (YOLOv8n)</li>
<li>Stable object tracking</li>
<li>Efficient GPU utilization</li>
<li>Easy to extend</li>
</ul>

<br>

<b>⚠️ Limitations:</b>
<ul>
<li>Struggles with heavy occlusion</li>
<li>Possible ID switching</li>
<li>Depends on detection quality</li>
</ul>

<br>

<b>🔧 Future Improvements:</b>
<ul>
<li>Upgrade to YOLOv8m/l/x</li>
<li>Integrate StrongSORT or ByteTrack</li>
<li>Optimize with TensorRT</li>
<li>Deploy as API</li>
</ul>

<br>

<b>📚 Applications:</b>
<ul>
<li>Traffic monitoring</li>
<li>Crowd analysis</li>
<li>Retail analytics</li>
<li>Surveillance systems</li>
</ul>

<br>

<b>📜 License:</b> MIT  
<br>
<b>⭐ Credits:</b> Ultralytics, DeepSORT, OpenCV  
<br>
<b>💡 Author:</b> Phat - An Enthusiast in Computer Vision, MultiModal Image Processing and Generative AI

</div>