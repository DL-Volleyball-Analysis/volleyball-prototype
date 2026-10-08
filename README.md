> **Archived (October 2026).** This repository is kept read-only for the record of the NTOU capstone.
> Ongoing work, including court registration and landing detection, is in
> [volleyball-analysis](https://github.com/DL-Volleyball-Analysis/volleyball-analysis).

# Volleyball Prototype | 排球分析原型

Early research prototype for volleyball video analysis using deep learning. Based on [VolleyVision](https://github.com/shukkkur/VolleyVision).

排球影片分析的早期研究原型。基於 [VolleyVision](https://github.com/shukkkur/VolleyVision) 開發。

---

## Project Structure | 專案結構

```
volleyball-prototype/
├── volleyball_detection/     # Ball detection and tracking | 球偵測與追蹤
├── player_detection/         # Player detection | 球員偵測
├── action_recognition/       # Action recognition | 動作識別
├── court_detection/          # Court segmentation | 場地偵測
├── models/                   # Pre-trained weights | 預訓練模型
├── assets/                   # Sample videos | 範例影片
├── utils/                    # Utility functions | 工具函數
├── requirements.txt          # Dependencies | 依賴套件
└── REFERENCES.md             # Citations | 引用資訊
```

---

## Features | 功能

| Module | Model | mAP50 | Description |
|--------|-------|-------|-------------|
| Ball Detection | YOLOv7-tiny | 74.1% | Fast ball tracking with DaSiamRPN |
| Player Detection | YOLOv8m | 97.2% | Real-time player detection |
| Action Recognition | YOLOv8m | 92.31% | 5 classes: block, defense, serve, set, spike |
| Court Detection | RoboFlow | 97.2% mIoU | Semantic segmentation |

---

## Quick Start | 快速開始

### Installation | 安裝

```bash
pip install -r requirements.txt
```

### Ball Tracking | 球追蹤

```bash
cd volleyball_detection
python3 volley_track.py --input_path ../assets/rallies/rally.mp4 --model yolov7 --marker circle --color yellow
```

### Player Detection | 球員偵測

```bash
cd player_detection
python3 main.py --model ../models/player_detection_yv8.pt --input_path ../assets/rallies/rally.mp4
```

### Action Recognition | 動作識別

```bash
cd action_recognition
python3 sliding_wndow.py --model ../models/action_recognition_yv8.pt --input_path ../assets/rallies/rally.mp4 --conf 0.5
```

### Court Detection | 場地偵測

```bash
cd court_detection
python3 court_detect.py ../assets/rallies/rally.mp4
```

Note: Court detection requires RoboFlow API key | 場地偵測需要 RoboFlow API key

---

## Models | 模型

Pre-trained models in `models/` folder | 預訓練模型位於 `models/` 資料夾：

| Model | File | Task |
|-------|------|------|
| Ball Detection | volleyball_detection_yv7.pt | YOLOv7 ball detection |
| Player Detection | player_detection_yv8.pt | YOLOv8 player detection |
| Action Recognition | action_recognition_yv8.pt | YOLOv8 action recognition |

---

## Parameters | 參數

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | Model choice (yolov7/roboflow) | yolov7 |
| `--marker` | Ball marker (circle/box) | circle |
| `--color` | Highlight color | yellow |
| `--conf` | Confidence threshold | 0.2 |
| `--gpu` | Enable GPU acceleration | False |
| `--imgsz` | Input image size | 640 |

---

## Requirements | 系統需求

- Python 3.8+
- PyTorch 2.0+
- OpenCV 4.5+
- CUDA (optional, for GPU)
- RoboFlow API key (for court detection)

---

## License and Attribution | 授權與引用

**IMPORTANT**: This project is based on [VolleyVision](https://github.com/shukkkur/VolleyVision) by Shukur Sabzaliev.

- **License**: CC BY-NC-ND 4.0
- **Citation Required**: You must cite the original VolleyVision project
- See `REFERENCES.md` for complete citation information

---

## References | 參考資料

- [Original VolleyVision](https://github.com/shukkkur/VolleyVision)
- [RoboFlow Platform](https://roboflow.com/)
- [YOLOv8 Documentation](https://docs.ultralytics.com/)

---

*Part of [DL-Volleyball-Analysis](https://github.com/DL-Volleyball-Analysis) - Senior Capstone Project*

*National Taiwan Ocean University - Department of Computer Science*
