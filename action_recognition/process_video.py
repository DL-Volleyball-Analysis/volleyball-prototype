import os
import cv2
import torch
import argparse
from ultralytics import YOLO
from collections import deque, Counter
import numpy as np

import warnings
warnings.filterwarnings("ignore")


# ---- Class names and colors ----
CLASS_NAMES = {0: 'block', 1: 'defense', 2: 'serve', 3: 'set', 4: 'spike'}
COLOR_MAP = {
    'block': (255, 0, 0),      # Blue (BGR)
    'defense': (0, 255, 0),    # Green
    'serve': (0, 0, 255),      # Red
    'set': (255, 255, 0),      # Yellow
    'spike': (0, 165, 255),    # Orange (BGR: (Blue=0, Green=165, Red=255))
}
DEFAULT_COLOR = (128, 128, 128)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='YOLOv8 Real-Time Volleyball Action Recognition')
    parser.add_argument('--model', required=True, help="Path to the trained YOLOv8 model weights (.pt file)")
    parser.add_argument('--input_path', required=True, help='Path to the input video file')
    parser.add_argument('--output_path', default='Output/output.mp4', help='Path to save the output video file')

    # Visualization toggles (inverse of previous API for clarity)
    parser.add_argument('--hide_conf', action='store_true', help='Hide the confidence scores on labels')
    parser.add_argument('--hide_labels', action='store_true', help='Hide the class labels on bounding boxes')

    # Detection params
    parser.add_argument('--conf', type=float, default=0.5, help='Object confidence threshold for detection')
    parser.add_argument('--max_det', type=int, default=300, help='Maximum number of detections per image')
    parser.add_argument('--classes', nargs='+', type=int, default=None, help='Filter by class IDs (e.g., --classes 0 2 4)')
    parser.add_argument('--imgsz', nargs=2, type=int, default=None, help='Inference resolution as `width height`')

    # Styling
    parser.add_argument('--line_width', type=int, default=2, help='Line width for bounding boxes')
    parser.add_argument('--font_size', type=float, default=0.7, help='Font size for labels')

    # System
    parser.add_argument('--verbose', action='store_true', help='Enable verbose output from the YOLO model')
    parser.add_argument('--gpu', action='store_true', help='Use GPU for inference if available')

    return parser.parse_args()


def draw_info_panel(frame: np.ndarray, frame_num: int, boxes, sliding_window: deque) -> None:
    """Draw a semi-transparent information panel on the right side of the frame."""
    h, w, _ = frame.shape
    panel_w = max(300, int(w * 0.2))
    panel_x1 = w - panel_w

    # Panel background
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x1, 0), (w, h), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)

    # Content
    header_font = cv2.FONT_HERSHEY_TRIPLEX
    font = cv2.FONT_HERSHEY_SIMPLEX
    y = 40

    # Frame number
    cv2.putText(frame, f"Frame: {frame_num}", (panel_x1 + 18, y), header_font, 0.8, (220, 220, 220), 1)
    y += 42

    # Current Actions header
    cv2.putText(frame, "CURRENT ACTIONS", (panel_x1 + 18, y), header_font, 0.9, (255, 255, 255), 2)
    cv2.line(frame, (panel_x1 + 18, y + 10), (w - 18, y + 10), (255, 255, 255), 1)
    y += 38

    # Current detections sorted by conf
    if boxes is not None and len(boxes) > 0:
        conf_np = boxes.conf.detach().cpu().numpy()
        cls_np = boxes.cls.detach().cpu().numpy()
        order = np.argsort(conf_np)[::-1]
        for i in order:
            cls_id = int(cls_np[i])
            cls_name = CLASS_NAMES.get(cls_id, 'Unknown')
            conf = float(conf_np[i])
            color = COLOR_MAP.get(cls_name, DEFAULT_COLOR)
            line = f"{cls_name.upper():<10} {conf:.2f}"
            cv2.putText(frame, line, (panel_x1 + 18, y), font, 0.85, color, 2)
            y += 30
    else:
        cv2.putText(frame, "No detections", (panel_x1 + 18, y), font, 0.8, (160, 160, 160), 1)
        y += 30

    # Recent trends header
    y += 24
    cv2.putText(frame, "RECENT TRENDS", (panel_x1 + 18, y), header_font, 0.9, (255, 255, 255), 2)
    cv2.line(frame, (panel_x1 + 18, y + 10), (w - 18, y + 10), (255, 255, 255), 1)
    y += 38

    trends = Counter([c for c in sliding_window if c is not None])
    if len(trends) == 0:
        cv2.putText(frame, "No recent actions", (panel_x1 + 18, y), font, 0.8, (160, 160, 160), 1)
        return
    for cls_name, cnt in trends.most_common(3):
        color = COLOR_MAP.get(cls_name, DEFAULT_COLOR)
        line = f"{cls_name.upper():<10} x{cnt}"
        cv2.putText(frame, line, (panel_x1 + 18, y), font, 0.85, color, 2)
        y += 30


def process_video(args: argparse.Namespace) -> None:
    # Device selection
    if args.gpu and torch.cuda.is_available():
        torch.cuda.set_device(0)
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Using CPU.")

    # Load model
    model = YOLO(args.model)

    # Validate extension
    video_exts = ('.mp4', '.avi', '.mkv', '.mov', '.mpv')
    if not args.input_path.lower().endswith(video_exts):
        raise ValueError(f"Invalid input format. Supported formats are: {video_exts}")

    # Open video
    cap = cv2.VideoCapture(args.input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Output writer
    out_dir = os.path.dirname(args.output_path) or '.'
    os.makedirs(out_dir, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output_path, fourcc, fps, (frame_w, frame_h))

    # Sliding window last ~2 seconds
    window_len = max(int(fps * 2), 20)
    sliding_window = deque(maxlen=window_len)

    frame_num = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_num += 1

        # Inference
        if args.imgsz:
            results = model.predict(
                frame,
                imgsz=args.imgsz,
                conf=args.conf,
                max_det=args.max_det,
                classes=args.classes,
                verbose=args.verbose,
            )
        else:
            results = model.predict(
                frame,
                conf=args.conf,
                max_det=args.max_det,
                classes=args.classes,
                verbose=args.verbose,
            )

        annotated = frame.copy()
        boxes = results[0].boxes

        # Draw detections
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            cls_ids = boxes.cls.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()

            for (x1, y1, x2, y2), cls_id, conf in zip(xyxy, cls_ids, confs):
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                cls_name = CLASS_NAMES.get(int(cls_id), 'Unknown')
                color = COLOR_MAP.get(cls_name, DEFAULT_COLOR)

                # Main box (outline + inner for clarity)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 0), max(1, args.line_width - 1))
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, args.line_width)

                # Label text
                parts = []
                if not args.hide_labels:
                    parts.append(cls_name)
                if not args.hide_conf:
                    parts.append(f"{float(conf):.2f}")
                label = " ".join(parts)
                if label:
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, args.font_size, 2)
                    bg_x1 = x1
                    bg_y1 = max(int(y1 - th - 10), 0)
                    bg_x2 = x1 + tw + 10
                    bg_y2 = y1

                    # Semi-transparent label background
                    ov = annotated.copy()
                    cv2.rectangle(ov, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
                    annotated = cv2.addWeighted(ov, 0.6, annotated, 0.4, 0)
                    cv2.putText(annotated, label, (x1 + 5, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, args.font_size, (255, 255, 255), 2)

            # Update sliding window with classes of this frame
            frame_classes = [CLASS_NAMES.get(int(cid), 'Unknown') for cid in cls_ids]
            sliding_window.extend(frame_classes)
        else:
            sliding_window.append(None)

        # Side panel
        draw_info_panel(annotated, frame_num, boxes, sliding_window)

        out.write(annotated)

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Done. Saved to {args.output_path}")


if __name__ == "__main__":
    args = parse_arguments()
    process_video(args)


