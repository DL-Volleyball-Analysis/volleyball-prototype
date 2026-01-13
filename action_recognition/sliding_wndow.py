import os
import cv2
import torch
import argparse
from ultralytics import YOLO
from collections import deque, Counter
import numpy as np

import warnings
warnings.filterwarnings("ignore")


# Parse command-line arguments
parser = argparse.ArgumentParser(description='YOLOv8 Image/Video Processing')
parser.add_argument('--model', required=True, help="Path to model's weights")
parser.add_argument('--input_path', required=True,
                    help='Path to the input image or video file')
parser.add_argument('--output_path', default='Output/output.jpg',
                    help='Output directory path (for images) or output file path (for videos)')
parser.add_argument('--show_conf', default=False, action='store_true',
                    help='Whether to show the confidence scores')
parser.add_argument('--show_labels', default=False,
                    action='store_true', help='Whether to show the labels')
parser.add_argument('--conf', type=float, default=0.5,
                    help='Object confidence threshold for detection')
parser.add_argument('--max_det', type=int, default=300,
                    help='Maximum number of detections per image')
parser.add_argument('--classes', nargs='+', default=None,
                    help='List of classes to detect')
parser.add_argument('--line_width', type=int, default=3,
                    help='Line width for bounding box visualization')
parser.add_argument('--font_size', type=float, default=3,
                    help='Font size for label visualization')
parser.add_argument('--verbose', default=False, action='store_true',
                    help='Print the predicted results information')
parser.add_argument('--imgsz', nargs=2, type=int, default=None,
                    help='Model inference resolution `width height`')
parser.add_argument('--gpu', default=False,
                    action='store_true', help='Whether to use GPU')
args = parser.parse_args()

if args.gpu:
    torch.cuda.set_device(0)

# Load the YOLOv8 model
model = YOLO(args.model)
classes = {0: 'block', 1: 'defense', 2: 'serve', 3: 'set', 4: 'spike'}

formats = ('.mp4', '.avi', '.mkv', '.mov', '.mpv')
is_video = args.input_path.endswith(formats)


if is_video:
    # Open the video file
    cap = cv2.VideoCapture(args.input_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Create the output directory if it doesn't exist
    os.makedirs(os.path.split(args.output_path)[0], exist_ok=True)

    # Define the codec and create VideoWriter object (mp4v for .mp4 compatibility)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output_path, fourcc, fps, frame_size)

    # event_list = deque(maxlen=10)  # deprecated: verbose info at the top of the frame
    # event_detected = deque(maxlen=15)  # deprecated: top/bottom banners
    # sliding_window = deque(maxlen=5)  # deprecated: sliding window for event banner

    # Event will be declared when
    # the event_counter exceeds 3
    event = False
    event_counter = 0

    # Loop through the video frames
    frame_num = 1
    while cap.isOpened():
        # Read a frame from the video
        success, frame = cap.read()

        if success:
            if args.imgsz:
                results = model.predict(frame,
                                        imgsz=args.imgsz,
                                        conf=args.conf,
                                        max_det=args.max_det,
                                        classes=args.classes,
                                        verbose=args.verbose)
            else:
                results = model.predict(frame,
                                        conf=args.conf,
                                        max_det=args.max_det,
                                        classes=args.classes,
                                        verbose=args.verbose)

            annotated_frame = frame.copy()
            boxes = results[0].boxes

            font_scale = 2  # 0.8
            thickness = 2  # 1
            font = cv2.FONT_HERSHEY_SIMPLEX

            # Deprecated: 移除頂部/底部的大型事件文字顯示
            # (使用者需求：改為右側側欄顯示各偵測之動作與信心分數)

            # --- Draw per-detection bounding boxes and labels on each frame ---
            # 取出 box 座標、類別與信心分數
            if boxes is not None and len(boxes) > 0:
                # numpy 轉換以便後續整數化
                xyxy_list = boxes.xyxy.cpu().numpy()
                cls_list = boxes.cls.cpu().tolist()
                conf_list = boxes.conf.cpu().tolist()

                line_w = args.line_width if hasattr(args, 'line_width') else 3
                fs = args.font_size if hasattr(args, 'font_size') else 0.8

                for (x1, y1, x2, y2), cls_idx, conf in zip(xyxy_list, cls_list, conf_list):
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    # 邊界框（強化視覺：外框 + 內陰影）
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 0), max(1, line_w-1))
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), line_w)

                    # 準備標籤內容
                    label_parts = []
                    if args.show_labels:
                        label_parts.append(classes.get(int(cls_idx), str(int(cls_idx))))
                    if args.show_conf:
                        label_parts.append(f"{conf:.2f}")
                    if label_parts:
                        label_text = " ".join(label_parts)
                        # 計算文字背景尺寸並畫在框上方（帶背景條）
                        (tw, th), _ = cv2.getTextSize(label_text, font, fs, thickness)
                        bg_x1 = x1
                        bg_y1 = max(y1 - th - 10, 0)
                        bg_x2 = x1 + tw + 12
                        bg_y2 = y1
                        cv2.rectangle(annotated_frame, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 255, 0), -1)
                        cv2.putText(annotated_frame, label_text, (x1 + 6, y1 - 6), font, fs, (0, 0, 0), thickness)

                # 右側側欄：顯示各偵測之動作與信心分數（排序 by conf）
                side_w = max(260, int(annotated_frame.shape[1] * 0.18))
                panel_x1 = annotated_frame.shape[1] - side_w
                panel_y1 = 0
                panel_x2 = annotated_frame.shape[1]
                panel_y2 = annotated_frame.shape[0]

                # 半透明背景
                overlay = annotated_frame.copy()
                cv2.rectangle(overlay, (panel_x1, panel_y1), (panel_x2, panel_y2), (0, 0, 0), -1)
                alpha = 0.35
                annotated_frame = cv2.addWeighted(overlay, alpha, annotated_frame, 1 - alpha, 0)

                # 標題
                header = "Actions"
                (htw, hth), _ = cv2.getTextSize(header, font, 1.0, 2)
                cv2.putText(annotated_frame, header, (panel_x1 + 16, 40), font, 1.0, (255, 255, 255), 2)

                # 內容（依信心分數排序）
                order = np.argsort(np.array(conf_list))[::-1]
                y_cursor = 80
                for idx in order:
                    cls_idx = int(cls_list[idx])
                    conf = float(conf_list[idx])
                    line = f"{classes.get(cls_idx, str(cls_idx)).upper()}  {conf:.2f}"
                    cv2.putText(annotated_frame, line, (panel_x1 + 16, y_cursor), font, 0.9, (255, 255, 255), 2)
                    y_cursor += 36

            # Write the annotated frame to the output video
            out.write(annotated_frame)
            frame_num += 1
        else:
            # Break the loop if the end of the video is reached
            break

    # Release the video capture object, close the display window, and release the output video writer
    cap.release()
    cv2.destroyAllWindows()
    out.release()

else:
    raise ValueError(
        f"Invalid input format. Please provide one from: {formats}")
