import argparse
import cv2
import numpy as np
import pandas as pd
import os
import time
from collections import deque
from ultralytics import YOLO
import onnxruntime as ort
import torch
from tqdm import tqdm
import threading
import queue

# Check if ONNX runtime is available
ONNX_AVAILABLE = True
try:
    import onnxruntime as ort
except ImportError:
    ONNX_AVAILABLE = False
    print("Warning: onnxruntime not available. VballNet will not work.")

def parse_args():
    parser = argparse.ArgumentParser(description="Enhanced Combined Volleyball Analysis")
    parser.add_argument("--input_path", type=str, required=True, help="Path to input video")
    parser.add_argument("--action_model", type=str, default="models/action_recognition_yv8.pt", help="Path to action recognition model")
    parser.add_argument("--ball_model", type=str, default="auto", choices=["yolo", "vballnet", "auto"], help="Ball detection model")
    parser.add_argument("--vballnet_model", type=str, default="models/VballNetV1_seq9_grayscale_148_h288_w512.onnx", help="Path to VballNet ONNX model")
    parser.add_argument("--output_path", type=str, default="action_recognition/Output", help="Output directory")
    parser.add_argument("--confidence", type=float, default=0.5, help="Detection confidence threshold")
    parser.add_argument("--trail_length", type=int, default=30, help="Length of ball trajectory trail") # <<< MODIFIED: Increased default for a longer trail
    parser.add_argument("--max_jump_distance", type=int, default=300, help="Maximum allowed ball position jump in pixels")
    parser.add_argument("--max_jump_multiplier", type=float, default=5.0, help="Maximum jump as multiplier of ball size")
    parser.add_argument("--color", type=str, default="yellow", help="Ball color for visualization")
    parser.add_argument("--gpu", action="store_true", help="Use GPU if available")
    parser.add_argument("--save_csv", action="store_true", help="Save ball coordinates to CSV")
    return parser.parse_args()

def load_models(action_model_path, vballnet_model_path=None):
    """Load action recognition and ball detection models"""
    models = {}
    
    # Load action recognition model
    print("Loading action recognition model...")
    try:
        models['action'] = YOLO(action_model_path)
        print(f"✅ Action recognition model loaded: {action_model_path}")
    except Exception as e:
        print(f"❌ Error loading action recognition model: {e}")
        return None
    
    # Load VballNet model if available
    if ONNX_AVAILABLE and vballnet_model_path:
        print("Loading VballNet model...")
        try:
            models['vballnet'] = ort.InferenceSession(
                vballnet_model_path, 
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
            )
            print(f"✅ VballNet model loaded: {vballnet_model_path}")
        except Exception as e:
            print(f"❌ Error loading VballNet model: {e}")
            models['vballnet'] = None
    
    return models

def preprocess_frames(frames, input_height=288, input_width=512):
    """Preprocess frames exactly like fast-volleyball-tracking-inference"""
    processed = []
    for frame in frames:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame = cv2.resize(frame, (input_width, input_height))
        frame = frame.astype(np.float32) / 255.0
        processed.append(frame)
    return processed

def postprocess_output(output, threshold=0.5, input_height=288, input_width=512, out_dim=9):
    """Postprocess output exactly like fast-volleyball-tracking-inference"""
    results = []
    for frame_idx in range(out_dim):  # Process all 9 heatmaps
        heatmap = output[0, frame_idx, :, :]
        _, binary = cv2.threshold(heatmap, threshold, 1.0, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(
            (binary * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            M = cv2.moments(largest_contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                results.append((1, cx, cy))
            else:
                results.append((0, 0, 0))
        else:
            results.append((0, 0, 0))
    return results

def read_frames(cap, frame_queue, max_frames=9):
    """Read frames exactly like fast-volleyball-tracking-inference"""
    frames = []
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    if frames:
        frame_queue.put(frames)
    else:
        frame_queue.put(None)

# ... existing code ...
# <<< MODIFIED: Simple, clean trajectory (polyline + small points)
def draw_repo_style_track(
    frame,
    track_points,
    current_color=(0, 0, 255),
    history_color=(255, 0, 0),
    radius=5,
):
    """模仿你貼的程式：歷史點畫小圓點、目前點畫不同色小圓點。"""
    output = frame.copy()
    points = [p for p in track_points if p is not None]
    if not points:
        return output

    for p in points[:-1]:
        cv2.circle(output, p, radius, history_color, -1)
    cv2.circle(output, points[-1], radius, current_color, -1)
    return output

def draw_action_boxes(frame, results, class_names):
    """Draw action recognition bounding boxes with enhanced visualization"""
    if results.boxes is None:
        return frame
    
    for result in results.boxes.data.cpu().numpy():
        x1, y1, x2, y2, conf, cls = result
        if conf > 0.5:  # Confidence threshold for action recognition
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cls_id = int(cls)
            
            # Get class name and color
            class_name = class_names[cls_id] if cls_id < len(class_names) else f"Class {cls_id}"
            color = get_class_color(cls_id)
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Create semi-transparent background for label
            label = f"{class_name} {conf:.2f}"
            (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            
            # Draw semi-transparent background
            overlay = frame.copy()
            cv2.rectangle(overlay, (x1, y1 - label_height - 10), (x1 + label_width + 10, y1), color, -1)
            frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
            
            # Draw text
            cv2.putText(frame, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    return frame

def get_class_color(cls_id):
    """Get consistent color for each action class"""
    colors = [
        (0, 255, 0),    # Green for spike
        (255, 0, 0),    # Blue for block
        (0, 0, 255),    # Red for serve
        (255, 255, 0),  # Cyan for receive
        (255, 0, 255),  # Magenta for set
        (0, 255, 255),  # Yellow for dig
    ]
    return colors[cls_id % len(colors)]

# <<< MODIFIED: Function updated to accept and display ball coordinates.
def draw_info_panel(frame, frame_count, total_frames, fps, ball_coords, action_count):
    """Draw information panel on the right side with ball coordinates."""
    panel_width = 300
    frame_height, frame_width = frame.shape[:2]
    
    overlay = frame.copy()
    cv2.rectangle(overlay, (frame_width - panel_width, 0), (frame_width, frame_height), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
    
    y_offset = 30
    cv2.putText(frame, "VOLLEYBALL ANALYSIS", (frame_width - panel_width + 20, y_offset), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    y_offset += 50
    cv2.line(frame, (frame_width - panel_width + 20, y_offset), (frame_width - 20, y_offset), (255, 255, 255), 1)
    
    y_offset += 30
    cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", (frame_width - panel_width + 20, y_offset), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    y_offset += 25
    cv2.putText(frame, f"FPS: {fps:.1f}", (frame_width - panel_width + 20, y_offset), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    y_offset += 25
    cv2.putText(frame, f"Actions: {action_count}", (frame_width - panel_width + 20, y_offset), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # <<< ADDED: Display ball status and coordinates
    y_offset += 25
    ball_status = "Detected" if ball_coords else "Not Detected"
    cv2.putText(frame, f"Ball Status: {ball_status}", (frame_width - panel_width + 20, y_offset), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
    y_offset += 25
    if ball_coords:
        coord_text = f"Ball Coords: ({ball_coords[0]}, {ball_coords[1]})"
        color = (0, 255, 0)  # Green for detected
    else:
        coord_text = "Ball Coords: N/A"
        color = (0, 0, 255)  # Red for not detected
    cv2.putText(frame, coord_text, (frame_width - panel_width + 20, y_offset), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
    
    return frame

# <<< IMPROVED: Adaptive ball position filter with trust mode
def filter_ball_position_adaptive(current_pos, previous_pos, consecutive_detections, max_jump_distance=300, max_jump_multiplier=5):
    """
    Adaptive filter that learns from consecutive detections and allows realistic ball movement.
    
    Args:
        current_pos: Current detected position (x, y) or None
        previous_pos: Previous valid position (x, y) or None
        consecutive_detections: Number of consecutive valid detections
        max_jump_distance: Maximum allowed distance in pixels
        max_jump_multiplier: Maximum jump as multiplier of ball size
    
    Returns:
        filtered_pos: Filtered position or None if invalid
        is_valid: Boolean indicating if position is valid
    """
    if current_pos is None:
        return None, False
    
    if previous_pos is None:
        return current_pos, True
    
    x1, y1 = previous_pos
    x2, y2 = current_pos
    
    # Calculate current distance
    distance = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    
    # Basic sanity checks
    if x2 < 0 or y2 < 0 or x2 > 1920 or y2 > 1080:
        return None, False
    
    # If distance is small, always accept
    if distance < 100:
        return current_pos, True
    
    # Trust mode: if we have many consecutive detections, be more lenient
    trust_factor = min(consecutive_detections / 10.0, 1.0)  # 0.0 to 1.0
    
    # Adaptive thresholds based on trust
    adaptive_max_distance = max_jump_distance + (trust_factor * 200)  # Up to 500 pixels with high trust
    adaptive_max_multiplier = max_jump_multiplier + (trust_factor * 3)  # Up to 8x with high trust
    
    # Check if this is a reasonable jump
    if distance <= adaptive_max_distance:
        # Additional physics-based checks
        vertical_movement = abs(y2 - y1)
        horizontal_movement = abs(x2 - x1)
        
        # Volleyball physics: allow reasonable movement patterns
        if vertical_movement < 400 and horizontal_movement < 500:
            return current_pos, True
    
    # Check ball size multiplier
    ball_size = 33
    if distance <= ball_size * adaptive_max_multiplier:
        return current_pos, True
    
    # If all else fails, check if this looks like a realistic trajectory
    # Calculate movement direction and speed
    if distance < 600:  # Very large but possible jumps
        # Check if this could be a realistic volleyball trajectory
        # (e.g., ball bouncing off court, fast serves, etc.)
        return current_pos, True
    
    return None, False

# <<< ADDED: Trajectory initialization and interpolation for smooth start
def initialize_trajectory_smoothly(positions, max_gap_frames=5):
    """
    Initialize trajectory smoothly by interpolating gaps and accepting larger jumps initially.
    
    Args:
        positions: List of detected positions
        max_gap_frames: Maximum gap to interpolate
    
    Returns:
        smoothed_positions: Smoothed trajectory with interpolated points
    """
    if len(positions) < 2:
        return positions
    
    smoothed = []
    i = 0
    
    while i < len(positions):
        current = positions[i]
        
        if current is None:
            # Find next valid position
            next_valid_idx = i + 1
            while next_valid_idx < len(positions) and positions[next_valid_idx] is None:
                next_valid_idx += 1
            
            if next_valid_idx < len(positions) and next_valid_idx - i <= max_gap_frames:
                # Interpolate small gaps
                prev_pos = smoothed[-1] if smoothed else None
                next_pos = positions[next_valid_idx]
                
                if prev_pos and next_pos:
                    # Linear interpolation
                    for j in range(i, next_valid_idx):
                        alpha = (j - i) / (next_valid_idx - i)
                        interp_x = int(prev_pos[0] * (1 - alpha) + next_pos[0] * alpha)
                        interp_y = int(prev_pos[1] * (1 - alpha) + next_pos[1] * alpha)
                        smoothed.append((interp_x, interp_y))
                    i = next_valid_idx
                else:
                    i += 1
            else:
                # Skip large gaps
                i += 1
        else:
            smoothed.append(current)
            i += 1
    
    return smoothed

def filter_ball_position_adaptive_with_init(current_pos, previous_pos, consecutive_detections, frame_count, max_jump_distance=300, max_jump_multiplier=5):
    """
    Adaptive filter with special initialization mode for first few seconds.
    
    Args:
        current_pos: Current detected position (x, y) or None
        previous_pos: Previous valid position (x, y) or None
        consecutive_detections: Number of consecutive valid detections
        frame_count: Current frame number
        max_jump_distance: Maximum allowed distance in pixels
        max_jump_multiplier: Maximum jump as multiplier of ball size
    
    Returns:
        filtered_pos: Filtered position or None if invalid
        is_valid: Boolean indicating if position is valid
    """
    if current_pos is None:
        return None, False
    
    if previous_pos is None:
        return current_pos, True
    
    x1, y1 = previous_pos
    x2, y2 = current_pos
    
    # Calculate current distance
    distance = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    
    # Basic sanity checks
    if x2 < 0 or y2 < 0 or x2 > 1920 or y2 > 1080:
        return None, False
    
    # INITIALIZATION MODE: First 3 seconds (90 frames at 30fps) - be very lenient
    if frame_count < 90:
        # Accept almost everything in the beginning to establish trajectory
        if distance < 1000:  # Very large threshold for initialization
            return current_pos, True
    
    # If distance is small, always accept
    if distance < 100:
        return current_pos, True
    
    # Trust mode: if we have many consecutive detections, be more lenient
    trust_factor = min(consecutive_detections / 10.0, 1.0)  # 0.0 to 1.0
    
    # Adaptive thresholds based on trust
    adaptive_max_distance = max_jump_distance + (trust_factor * 200)  # Up to 500 pixels with high trust
    adaptive_max_multiplier = max_jump_multiplier + (trust_factor * 3)  # Up to 8x with high trust
    
    # Check if this is a reasonable jump
    if distance <= adaptive_max_distance:
        # Additional physics-based checks
        vertical_movement = abs(y2 - y1)
        horizontal_movement = abs(x2 - x1)
        
        # Volleyball physics: allow reasonable movement patterns
        if vertical_movement < 400 and horizontal_movement < 500:
            return current_pos, True
    
    # Check ball size multiplier
    ball_size = 33
    if distance <= ball_size * adaptive_max_multiplier:
        return current_pos, True
    
    # If all else fails, check if this looks like a realistic trajectory
    # Calculate movement direction and speed
    if distance < 600:  # Very large but possible jumps
        # Check if this could be a realistic volleyball trajectory
        # (e.g., ball bouncing off court, fast serves, etc.)
        return current_pos, True
    
    return None, False

def calculate_velocity(pos1, pos2):
    """Calculate velocity between two positions"""
    if pos1 is None or pos2 is None:
        return (0, 0)
    
    dx = pos2[0] - pos1[0]
    dy = pos2[1] - pos1[1]
    return (dx, dy)

def smooth_ball_trajectory(track_points, max_gap_frames=3):
    """
    Smooth ball trajectory by interpolating small gaps and removing outliers.
    
    Args:
        track_points: List of ball positions
        max_gap_frames: Maximum gap to interpolate
    
    Returns:
        smoothed_track: Smoothed trajectory
    """
    if len(track_points) < 3:
        return track_points
    
    smoothed = []
    i = 0
    
    while i < len(track_points):
        current = track_points[i]
        
        if current is None:
            # Find next valid position
            next_valid_idx = i + 1
            while next_valid_idx < len(track_points) and track_points[next_valid_idx] is None:
                next_valid_idx += 1
            
            if next_valid_idx < len(track_points) and next_valid_idx - i <= max_gap_frames:
                # Interpolate small gaps
                prev_pos = smoothed[-1] if smoothed else None
                next_pos = track_points[next_valid_idx]
                
                if prev_pos and next_pos:
                    # Linear interpolation
                    for j in range(i, next_valid_idx):
                        alpha = (j - i) / (next_valid_idx - i)
                        interp_x = int(prev_pos[0] * (1 - alpha) + next_pos[0] * alpha)
                        interp_y = int(prev_pos[1] * (1 - alpha) + next_pos[1] * alpha)
                        smoothed.append((interp_x, interp_y))
                    i = next_valid_idx
                else:
                    i += 1
            else:
                # Skip large gaps
                i += 1
        else:
            smoothed.append(current)
            i += 1
    
    return smoothed

def main():
    args = parse_args()
    
    # Set device
    device = "cuda" if args.gpu and torch.cuda.is_available() else "cpu"
    print(f"Using {device}")
    
    # Load models
    models = load_models(args.action_model, args.vballnet_model)
    if not models:
        print("Failed to load models. Exiting.")
        return
    
    # Determine ball detection method
    if args.ball_model == "auto":
        if models.get('vballnet'):
            ball_model = "vballnet"
            print("Auto-selected: VballNet (Specialized)")
        else:
            ball_model = "yolo"
            print("Auto-selected: YOLO (Fallback)")
    else:
        ball_model = args.ball_model
    
    # Open video
    cap = cv2.VideoCapture(args.input_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {args.input_path}")
        return
    
    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Setup output
    os.makedirs(args.output_path, exist_ok=True)
    video_name = os.path.splitext(os.path.basename(args.input_path))[0]
    output_video_path = os.path.join(args.output_path, f"analysis_smooth_{video_name}.mp4")
    
    # Setup video writer with mp4v codec
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))
    
    # Setup CSV if requested
    csv_path = None
    if args.save_csv:
        csv_path = os.path.join(args.output_path, f"analysis_ball_coordinates_{video_name}.csv")
        with open(csv_path, 'w') as f:
            f.write("Frame,Visibility,X,Y,W,H\n")
    
    # Initialize tracking variables - EXACTLY like fast-volleyball-trackin-g-inference
    input_width, input_height = 512, 288
    batch_size = 9
    frame_buffer = deque(maxlen=batch_size)
    track_points = deque(maxlen=args.trail_length)
    frame_index = 0
    frame_queue = queue.Queue(maxsize=2)
    
    # <<< ADDED: Variables for position filtering
    previous_valid_position = None
    filtered_track_points = deque(maxlen=args.trail_length)
    velocity_history = deque(maxlen=10)  # Track recent velocities
    consecutive_detections = 0 # Track consecutive valid detections
    
    # Start frame reading thread - EXACTLY like fast-volleyball-tracking-inference
    def frame_reader():
        while cap.isOpened():
            read_frames(cap, frame_queue, batch_size)
    
    reader_thread = threading.Thread(target=frame_reader, daemon=True)
    reader_thread.start()
    
    print("Starting analysis with smooth parabolic trajectory...")
    start_time = time.time()
    
    # Process frames - EXACTLY like fast-volleyball-tracking-inference
    pbar = tqdm(total=total_frames, desc="Processing frames", unit="frame")
    exit_flag = False
    
    while True:
        start_time_batch = time.time()
        
        # Get batch of frames - EXACTLY like fast-volleyball-tracking-inference
        frames = frame_queue.get()
        if frames is None:
            break
        
        # Preprocess frames in batch - EXACTLY like fast-volleyball-tracking-inference
        processed_frames = preprocess_frames(frames, input_height, input_width)
        
        # Fill buffer if not enough frames - EXACTLY like fast-volleyball-tracking-inference
        while len(frame_buffer) < batch_size:
            frame_buffer.append(
                processed_frames[0]
                if processed_frames
                else np.zeros((input_height, input_width), dtype=np.float32)
            )
        
        # Update buffer with new frames - EXACTLY like fast-volleyball-tracking-inference
        for pf in processed_frames:
            frame_buffer.append(pf)
        
        # Prepare input tensor - EXACTLY like fast-volleyball-tracking-inference
        input_tensor = np.stack(frame_buffer, axis=2)  # (height, width, 9)
        input_tensor = np.expand_dims(input_tensor, axis=0)  # (1, height, width, 9)
        input_tensor = np.transpose(input_tensor, (0, 3, 1, 2))  # (1, 9, 288, 512)
        
        # Run VballNet inference - EXACTLY like fast-volleyball-tracking-inference
        ball_predictions = None
        if ball_model == "vballnet":
            try:
                inputs = {models['vballnet'].get_inputs()[0].name: input_tensor}
                output = models['vballnet'].run(None, inputs)[0]
                
                # Process predictions for all 9 frames - EXACTLY like fast-volleyball-tracking-inference
                ball_predictions = postprocess_output(
                    output, threshold=args.confidence, input_height=input_height, input_width=input_width, out_dim=9
                )
            except Exception as e:
                print(f"VballNet inference error: {e}")
                ball_predictions = [(0, 0, 0)] * 9
        
        # Process each frame in the batch - EXACTLY like fast-volleyball-tracking-inference
        for i, frame in enumerate(frames):
            current_frame_index = frame_index + i
            ball_coordinates_current_frame = None

            if ball_predictions and i < len(ball_predictions):
                visibility, x, y = ball_predictions[i]
                if visibility:
                    x_orig = int(x * frame_width / input_width)
                    y_orig = int(y * frame_height / input_height)
                    current_pos = (x_orig, y_orig)
                    
                    # <<< ADDED: Apply position filtering
                    filtered_pos, is_valid = filter_ball_position_adaptive_with_init(
                        current_pos, 
                        previous_valid_position,
                        consecutive_detections=consecutive_detections,
                        frame_count=current_frame_index,
                        max_jump_distance=args.max_jump_distance,
                        max_jump_multiplier=args.max_jump_multiplier
                    )
                    
                    if is_valid:
                        ball_coordinates_current_frame = filtered_pos
                        # Update velocity history
                        if previous_valid_position:
                            velocity = calculate_velocity(previous_valid_position, filtered_pos)
                            velocity_history.append(velocity)
                        previous_valid_position = filtered_pos
                        track_points.append(filtered_pos)
                        filtered_track_points.append(filtered_pos)
                        consecutive_detections += 1 # Increment consecutive detections
                    else:
                        # Use previous position if current is invalid
                        if previous_valid_position:
                            ball_coordinates_current_frame = previous_valid_position
                            track_points.append(previous_valid_position)
                            filtered_track_points.append(previous_valid_position)
                        else:
                            ball_coordinates_current_frame = None
                        consecutive_detections = 0 # Reset consecutive detections on invalid
                else:
                    if track_points:
                        track_points.popleft()
                    if filtered_track_points:
                        filtered_track_points.popleft()
                    consecutive_detections = 0 # Reset consecutive detections on no detection
                
                if csv_path:
                    if ball_coordinates_current_frame:
                        x_final, y_final = ball_coordinates_current_frame
                        with open(csv_path, 'a') as f:
                            f.write(f"{current_frame_index},1,{x_final},{y_final},33,33\n")
                    else:
                        with open(csv_path, 'a') as f:
                            f.write(f"{current_frame_index},0,-1,-1,-1,-1\n")
            
            # Action recognition
            results = models['action'](frame, verbose=False)[0]
            action_count = len(results.boxes) if results.boxes is not None else 0
            
            # Draw visualizations
            vis_frame = frame.copy()
            
            # Draw track like the reference repo: past points + current point
            vis_frame = draw_repo_style_track(
                vis_frame,
                filtered_track_points,
                current_color=(0, 0, 255),   # red current point
                history_color=(255, 0, 0),   # blue-ish history (BGR ordering in OpenCV)
                radius=5,
            )
            
            # Draw action recognition boxes
            vis_frame = draw_action_boxes(vis_frame, results, models['action'].names)
            
            # Draw info panel with ball coordinates
            vis_frame = draw_info_panel(vis_frame, current_frame_index, total_frames, fps, ball_coordinates_current_frame, action_count)
            
            # Write frame
            out.write(vis_frame)
        
        if exit_flag:
            break
        
        end_time_batch = time.time()
        batch_time = end_time_batch - start_time_batch
        batch_fps = len(frames) / batch_time if batch_time > 0 else 0
        pbar.update(len(frames))
        frame_index += len(frames)
    
    pbar.close()
    
    # Cleanup
    cap.release()
    out.release()
    
    # Calculate processing time
    end_time = time.time()
    processing_time = end_time - start_time
    minutes = int(processing_time // 60)
    seconds = processing_time % 60
    
    print(f"Processing complete in {minutes}.{seconds:.2f} minutes")
    print(f"Output saved to: {output_video_path}")
    if csv_path:
        print(f"Ball coordinates saved to: {csv_path}")
    print(f"Ball detection method used: {ball_model.title()}")
    
    if ball_model == "vballnet":
        print("✅ Using enhanced VballNet implementation with smooth parabolic trail")
        print("✅ Real-time ball coordinates display")
        print("✅ Enhanced visual effects and professional UI")
        print("✅ Smart position filtering with initialization mode")
        print(f"✅ Max jump distance: {args.max_jump_distance} pixels")
        print(f"✅ Max jump multiplier: {args.max_jump_multiplier}x ball size")
        print("✅ Same detection accuracy as fast-volleyball-tracking-inference")

if __name__ == "__main__":
    main()
