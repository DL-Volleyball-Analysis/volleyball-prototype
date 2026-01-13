import cv2
import torch
import queue
import os
import argparse
import warnings
import copy
import numpy as np
from tqdm import tqdm
from datetime import datetime
from ultralytics import YOLO

# Suppress warnings
warnings.filterwarnings("ignore")


def get_color_bgr(color_name):
    """Convert color name to BGR tuple."""
    colors = {
        'yellow': (0, 255, 255), 'black': (0, 0, 0), 'white': (255, 255, 255),
        'red': (0, 0, 255), 'green': (0, 255, 0), 'blue': (255, 0, 0),
        'cyan': (255, 255, 0), 'purple': (128, 0, 128), 'gray': (128, 128, 128),
        'navy': (128, 0, 0)
    }
    return colors.get(color_name.lower(), (0, 255, 255))  # Default to yellow


def get_center_and_radius(bbox):
    """Extract center point and radius from bounding box."""
    if bbox is None:
        return None, 0
    x, y, w, h = map(int, bbox)
    center = (x + w // 2, y + h // 2)
    radius = max(1, (w + h) // 4)
    return center, radius


def draw_enhanced_trajectory(image, points_deque, base_color, max_points=15):
    """Draw a fading, continuous trajectory with enhanced current marker."""
    if len(points_deque) < 2:
        return
    
    # Draw the fading "comet" trail
    valid_points = [(i, point) for i, point in enumerate(points_deque) if point is not None]
    
    for i in range(len(valid_points) - 1):
        idx1, point1 = valid_points[i]
        idx2, point2 = valid_points[i + 1]
        
        center1, _ = get_center_and_radius(point1)
        center2, _ = get_center_and_radius(point2)
        
        if center1 is None or center2 is None:
            continue
        
        # Calculate fading properties (newer = brighter/thicker)
        alpha = 1.0 - (idx1 / max_points)  # Opacity fades with age
        thickness = max(1, int(8 * alpha))
        line_color = tuple(int(c * alpha) for c in base_color)
        
        # Draw line segment
        cv2.line(image, center1, center2, line_color, thickness)
    
    # Draw enhanced marker for current position
    if points_deque[0] is not None:
        center, radius = get_center_and_radius(points_deque[0])
        if center is not None:
            # Semi-transparent filled circle
            overlay = image.copy()
            cv2.circle(overlay, center, radius, base_color, -1)
            image[:] = cv2.addWeighted(overlay, 0.3, image, 0.7, 0)
            
            # Solid outline
            cv2.circle(image, center, radius, base_color, 3)
            
            # Center dot
            cv2.circle(image, center, 3, (255, 255, 255), -1)


def setup_arg_parser():
    """Setup command line argument parser."""
    parser = argparse.ArgumentParser(description="Enhanced Volleyball Tracking with Smooth Trajectory")
    parser.add_argument("--input_path", type=str, required=True, help="Path to input video")
    parser.add_argument("--output_path", type=str, default="", help="Path for output video")
    parser.add_argument("--confidence", type=float, default=0.2, help="YOLO detection confidence")
    parser.add_argument("--show", action='store_true', help="Show live preview")
    parser.add_argument("--color", type=str, default='yellow', 
                       choices=['black', 'white', 'red', 'green', 'purple', 'blue', 'yellow', 'cyan', 'gray', 'navy'],
                       help="Ball marker and trail color")
    parser.add_argument("--no_trace", action='store_true', help="Disable trajectory trail")
    parser.add_argument("--trail_length", type=int, default=15, help="Number of points in trajectory trail")
    parser.add_argument("--gpu", action='store_true', help="Use GPU if available")
    return parser.parse_args()


def main():
    args = setup_arg_parser()
    base_color = get_color_bgr(args.color)
    start_time = datetime.now()
    
    # GPU setup
    if args.gpu and torch.cuda.is_available():
        torch.cuda.set_device(0)
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Using CPU")
    
    # Validate input
    if not os.path.exists(args.input_path):
        print(f"Error: Input file not found at {args.input_path}")
        return
    
    # Setup output path
    if args.output_path == "":
        os.makedirs('Output', exist_ok=True)
        basename = os.path.basename(args.input_path)
        name, ext = os.path.splitext(basename)
        args.output_path = os.path.join("Output", f"enhanced_track_{name}.mp4")
    
    # Load YOLO model
    print("Loading YOLO model...")
    model = YOLO("yolo11n.pt")
    
    # Get sports ball class index
    try:
        name_dict = getattr(model.model, 'names', getattr(model, 'names', {}))
        sports_ball_idx = [idx for idx, name in (name_dict.items() if isinstance(name_dict, dict) else enumerate(name_dict)) if name == 'sports ball']
    except Exception:
        sports_ball_idx = [32]  # Default COCO index for 'sports ball'
    
    # Open video
    cap = cv2.VideoCapture(args.input_path)
    if not cap.isOpened():
        print("Error: Could not open video file")
        return
    
    # Video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output_path, fourcc, fps, (width, height))
    
    # Trajectory queue
    trajectory_points = queue.deque(maxlen=args.trail_length)
    
    # Find initial ball position
    print("Finding initial ball position...")
    bbox = (0, 0, 0, 0)
    frames_checked = 0
    
    while bbox == (0, 0, 0, 0) and frames_checked < 50:
        ret, frame = cap.read()
        if not ret:
            break
        frames_checked += 1
        
        pred = model.predict(frame, verbose=False, conf=args.confidence, classes=sports_ball_idx if sports_ball_idx else None)
        if len(pred) > 0 and len(pred[0].boxes) > 0:
            box = pred[0].boxes.xywh[0].cpu().numpy()
            bbox = (int(box[0] - box[2]/2), int(box[1] - box[3]/2), int(box[2]), int(box[3]))
    
    if bbox == (0, 0, 0, 0):
        print("Could not detect volleyball in initial frames. Exiting.")
        return
    
    # Initialize tracker
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ret, frame = cap.read()
    tracker = cv2.TrackerMIL_create()
    tracker.init(frame, bbox)
    
    print("Tracker initialized. Starting video processing...")
    
    # Main processing loop
    previous_bbox = bbox
    re_detect_counter = 0
    pbar = tqdm(total=total_frames, desc="Processing frames")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        pbar.update(1)
        ok, bbox = tracker.update(frame)
        re_detect_counter += 1
        
        if ok:
            # Check if tracker is stuck
            if re_detect_counter >= 15:
                if previous_bbox != (0, 0, 0, 0):
                    # Calculate distance between current and previous bbox
                    x1, y1, w1, h1 = previous_bbox
                    x2, y2, w2, h2 = bbox
                    center1 = (x1 + w1//2, y1 + h1//2)
                    center2 = (x2 + w2//2, y2 + h2//2)
                    distance = np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
                    
                    if distance < 10:  # Tracker stuck
                        ok = False
                
                previous_bbox = bbox
                re_detect_counter = 0
            
            trajectory_points.appendleft(bbox)
        
        if not ok:
            # Tracker failed, use YOLO to re-detect
            pred = model.predict(frame, verbose=False, conf=args.confidence, classes=sports_ball_idx if sports_ball_idx else None)
            if len(pred) > 0 and len(pred[0].boxes) > 0:
                box = pred[0].boxes.xywh[0].cpu().numpy()
                new_bbox = (int(box[0] - box[2]/2), int(box[1] - box[3]/2), int(box[2]), int(box[3]))
                
                if new_bbox != (0, 0, 0, 0):
                    tracker = cv2.TrackerMIL_create()
                    tracker.init(frame, new_bbox)
                    trajectory_points.appendleft(new_bbox)
                    previous_bbox = new_bbox
                else:
                    trajectory_points.appendleft(None)
            else:
                trajectory_points.appendleft(None)
        
        # Draw visualizations
        if not args.no_trace:
            draw_enhanced_trajectory(frame, trajectory_points, base_color, args.trail_length)
        
        out.write(frame)
        
        if args.show:
            cv2.imshow("Enhanced Volleyball Tracking", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == ord('p'):  # Pause
                cv2.waitKey(0)
    
    # Cleanup
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    pbar.close()
    
    end_time = datetime.now()
    processing_time = (end_time - start_time).total_seconds() / 60
    print(f"Processing complete in {processing_time:.2f} minutes")
    print(f"Output saved to: {args.output_path}")


if __name__ == "__main__":
    main()
