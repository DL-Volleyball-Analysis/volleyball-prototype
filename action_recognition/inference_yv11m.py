#!/usr/bin/env python3
"""
排球動作識別推論腳本 - 使用新的 action_recognition_yv11m.pt 模型
性能：mAP50 達到 94.49%，能夠準確識別五種排球動作：
- 攔網 (block)
- 接球 (receive) 
- 發球 (serve)
- 舉球 (set)
- 扣球 (spike)
"""

import os
import cv2
import torch
import argparse
from ultralytics import YOLO
from collections import deque, Counter
import numpy as np
import time

import warnings
warnings.filterwarnings("ignore")

# 動作類別和顏色映射
CLASS_NAMES = {0: 'block', 1: 'receive', 2: 'serve', 3: 'set', 4: 'spike'}
COLOR_MAP = {
    'block': (255, 0, 0),      # 藍色 (BGR)
    'receive': (0, 255, 0),    # 綠色
    'serve': (0, 0, 255),      # 紅色
    'set': (255, 255, 0),      # 黃色
    'spike': (0, 165, 255),    # 橙色
}
DEFAULT_COLOR = (128, 128, 128)

def parse_arguments():
    parser = argparse.ArgumentParser(description='YOLOv11 排球動作識別推論 - 高性能模型 (mAP50: 94.49%)')
    parser.add_argument('--model', default='../models/action_recognition_yv11m.pt', 
                       help="新模型路徑 (預設: action_recognition_yv11m.pt)")
    parser.add_argument('--input_path', required=True, help='輸入視頻路徑')
    parser.add_argument('--output_path', default='Output/actions_yv11m_inference.mp4', 
                       help='輸出視頻路徑')
    parser.add_argument('--conf', type=float, default=0.4, help='信心閾值 (預設: 0.4)')
    parser.add_argument('--max_det', type=int, default=300, help='最大偵測數量')
    parser.add_argument('--classes', nargs='+', type=int, default=None, 
                       help='指定動作類別 (0:block, 1:receive, 2:serve, 3:set, 4:spike)')
    parser.add_argument('--imgsz', nargs=2, type=int, default=None, 
                       help='推理解析度 (寬度 高度)')
    parser.add_argument('--line_width', type=int, default=3, help='邊界框線寬')
    parser.add_argument('--font_size', type=float, default=0.8, help='字體大小')
    parser.add_argument('--verbose', action='store_true', help='詳細輸出')
    parser.add_argument('--gpu', action='store_true', help='使用GPU加速')
    parser.add_argument('--show_stats', action='store_true', help='顯示統計資訊')
    
    return parser.parse_args()

def draw_performance_panel(frame, frame_num, fps, detections_count, action_stats):
    """繪製性能資訊面板"""
    h, w, _ = frame.shape
    panel_w = 350
    panel_x1 = w - panel_w
    
    # 半透明背景
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x1, 0), (w, h), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)
    
    # 標題
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, "YOLOv11 動作識別", (panel_x1 + 10, 30), font, 0.9, (255, 255, 255), 2)
    cv2.putText(frame, "mAP50: 94.49%", (panel_x1 + 10, 60), font, 0.7, (0, 255, 0), 2)
    
    # 性能資訊
    y = 90
    cv2.putText(frame, f"Frame: {frame_num}", (panel_x1 + 10, y), font, 0.6, (200, 200, 200), 1)
    y += 25
    cv2.putText(frame, f"FPS: {fps:.1f}", (panel_x1 + 10, y), font, 0.6, (200, 200, 200), 1)
    y += 25
    cv2.putText(frame, f"Detections: {detections_count}", (panel_x1 + 10, y), font, 0.6, (200, 200, 200), 1)
    
    # 動作統計
    y += 40
    cv2.putText(frame, "動作統計:", (panel_x1 + 10, y), font, 0.7, (255, 255, 255), 2)
    y += 30
    
    for action, count in action_stats.most_common(5):
        color = COLOR_MAP.get(action, DEFAULT_COLOR)
        cv2.putText(frame, f"{action.upper()}: {count}", 
                   (panel_x1 + 10, y), font, 0.6, color, 1)
        y += 25

def process_video(args):
    """處理視頻並進行動作識別"""
    print("🏐 排球動作識別推論 - YOLOv11 高性能模型")
    print(f"📊 模型性能: mAP50 = 94.49%")
    print(f"🎯 支援動作: {', '.join(CLASS_NAMES.values())}")
    print("-" * 50)
    
    # 設備選擇
    device = 'cuda' if args.gpu and torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        print(f"🚀 使用GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("💻 使用CPU")
    
    # 載入模型
    print(f"📦 載入模型: {args.model}")
    model = YOLO(args.model)
    
    # 開啟視頻
    cap = cv2.VideoCapture(args.input_path)
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟視頻: {args.input_path}")
    
    # 視頻資訊
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📹 視頻資訊: {frame_w}x{frame_h}, {fps:.1f} FPS, {total_frames} 幀")
    
    # 輸出設置
    out_dir = os.path.dirname(args.output_path) or '.'
    os.makedirs(out_dir, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output_path, fourcc, fps, (frame_w, frame_h))
    
    # 統計變數
    frame_num = 0
    start_time = time.time()
    action_stats = Counter()
    sliding_window = deque(maxlen=int(fps * 2))  # 2秒滑動窗口
    
    print("🎬 開始處理...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_num += 1
        current_time = time.time()
        elapsed_time = current_time - start_time
        current_fps = frame_num / elapsed_time if elapsed_time > 0 else 0
        
        # 推理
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
        detections_count = 0
        
        # 繪製偵測結果
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            cls_ids = boxes.cls.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            
            frame_actions = []
            for (x1, y1, x2, y2), cls_id, conf in zip(xyxy, cls_ids, confs):
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                cls_name = CLASS_NAMES.get(int(cls_id), 'Unknown')
                color = COLOR_MAP.get(cls_name, DEFAULT_COLOR)
                
                # 繪製邊界框
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 0), max(1, args.line_width - 1))
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, args.line_width)
                
                # 繪製標籤
                label = f"{cls_name} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, args.font_size, 2)
                bg_x1 = x1
                bg_y1 = max(int(y1 - th - 10), 0)
                bg_x2 = x1 + tw + 10
                bg_y2 = y1
                
                # 半透明標籤背景
                ov = annotated.copy()
                cv2.rectangle(ov, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
                annotated = cv2.addWeighted(ov, 0.6, annotated, 0.4, 0)
                cv2.putText(annotated, label, (x1 + 5, y1 - 8), 
                          cv2.FONT_HERSHEY_SIMPLEX, args.font_size, (255, 255, 255), 2)
                
                frame_actions.append(cls_name)
                action_stats[cls_name] += 1
                detections_count += 1
            
            sliding_window.extend(frame_actions)
        else:
            sliding_window.append(None)
        
        # 繪製性能面板
        if args.show_stats:
            draw_performance_panel(annotated, frame_num, current_fps, detections_count, action_stats)
        
        # 寫入輸出視頻
        out.write(annotated)
        
        # 進度顯示
        if frame_num % 30 == 0:  # 每30幀顯示一次
            progress = (frame_num / total_frames) * 100
            print(f"📈 進度: {progress:.1f}% ({frame_num}/{total_frames}) - FPS: {current_fps:.1f}")
    
    # 清理資源
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    # 最終統計
    total_time = time.time() - start_time
    avg_fps = frame_num / total_time if total_time > 0 else 0
    
    print("\n" + "="*50)
    print("🎉 處理完成!")
    print(f"📁 輸出文件: {args.output_path}")
    print(f"⏱️  總時間: {total_time:.2f} 秒")
    print(f"📊 平均FPS: {avg_fps:.2f}")
    print(f"🎯 動作統計:")
    for action, count in action_stats.most_common():
        print(f"   {action.upper()}: {count} 次")
    print("="*50)

if __name__ == "__main__":
    args = parse_arguments()
    process_video(args)
