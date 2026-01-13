#!/usr/bin/env python3
"""
綜合排球分析腳本 - 結合球追蹤和動作識別
使用 YOLOv11 模型進行高精度動作識別，同時追蹤排球軌跡
"""

import os
import cv2
import torch
import argparse
from ultralytics import YOLO
from collections import deque, Counter
import numpy as np
import time
import json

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

# 球追蹤顏色
BALL_COLOR = (0, 255, 255)  # 青色
BALL_TRAIL_COLOR = (255, 255, 0)  # 黃色軌跡

def parse_arguments():
    parser = argparse.ArgumentParser(description='綜合排球分析 - 球追蹤 + 動作識別')
    parser.add_argument('--input_path', required=True, help='輸入視頻路徑')
    parser.add_argument('--output_path', default='Output/combined_analysis.mp4', help='輸出視頻路徑')
    parser.add_argument('--action_model', default='../models/action_recognition_yv11m.pt', 
                       help='動作識別模型路徑')
    parser.add_argument('--ball_model', default='../models/volleyball_detection_yv7.pt', 
                       help='球檢測模型路徑 (使用YOLOv11兼容模型)')
    parser.add_argument('--conf_action', type=float, default=0.4, help='動作識別信心閾值')
    parser.add_argument('--conf_ball', type=float, default=0.3, help='球檢測信心閾值')
    parser.add_argument('--trail_length', type=int, default=30, help='球軌跡長度')
    parser.add_argument('--show_stats', action='store_true', help='顯示統計資訊')
    parser.add_argument('--save_trajectory', action='store_true', help='保存球軌跡數據')
    parser.add_argument('--gpu', action='store_true', help='使用GPU加速')
    
    return parser.parse_args()

def get_video_info(video_path):
    """獲取視頻信息"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    info = {
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS)
    }
    cap.release()
    return info

def draw_ball_trajectory(frame, ball_positions, trail_length):
    """繪製球軌跡"""
    if len(ball_positions) < 2:
        return frame
    
    # 繪製軌跡線
    for i in range(1, min(len(ball_positions), trail_length + 1)):
        pt1 = ball_positions[-i-1]
        pt2 = ball_positions[-i]
        if pt1 is not None and pt2 is not None:
            # 軌跡透明度隨距離遞減
            alpha = max(0.1, 1.0 - (i / trail_length))
            thickness = max(1, int(3 * alpha))
            cv2.line(frame, pt1, pt2, BALL_TRAIL_COLOR, thickness)
    
    return frame

def draw_ball_detection(frame, ball_boxes, ball_positions):
    """繪製球檢測結果"""
    if ball_boxes is not None and len(ball_boxes) > 0:
        xyxy = ball_boxes.xyxy.detach().cpu().numpy()
        confs = ball_boxes.conf.detach().cpu().numpy()
        
        for (x1, y1, x2, y2), conf in zip(xyxy, confs):
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
            
            # 繪製球邊界框
            cv2.rectangle(frame, (x1, y1), (x2, y2), BALL_COLOR, 2)
            
            # 繪製球中心點
            cv2.circle(frame, (center_x, center_y), 5, BALL_COLOR, -1)
            
            # 添加信心分數
            label = f"Ball {conf:.2f}"
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BALL_COLOR, 2)
            
            # 記錄球位置
            ball_positions.append((center_x, center_y))
    else:
        ball_positions.append(None)
    
    return frame

def draw_combined_panel(frame, frame_num, fps, action_stats, ball_count, rally_info):
    """繪製綜合資訊面板"""
    h, w, _ = frame.shape
    panel_w = 400
    panel_x1 = w - panel_w
    
    # 半透明背景
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x1, 0), (w, h), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    y = 30
    
    # 標題
    cv2.putText(frame, "🏐 綜合排球分析", (panel_x1 + 10, y), font, 0.9, (255, 255, 255), 2)
    y += 40
    cv2.putText(frame, "YOLOv11 + 球追蹤", (panel_x1 + 10, y), font, 0.7, (0, 255, 0), 2)
    y += 30
    
    # 性能資訊
    cv2.putText(frame, f"Frame: {frame_num}", (panel_x1 + 10, y), font, 0.6, (200, 200, 200), 1)
    y += 25
    cv2.putText(frame, f"FPS: {fps:.1f}", (panel_x1 + 10, y), font, 0.6, (200, 200, 200), 1)
    y += 25
    cv2.putText(frame, f"Ball Detections: {ball_count}", (panel_x1 + 10, y), font, 0.6, (200, 200, 200), 1)
    y += 40
    
    # 動作統計
    cv2.putText(frame, "🎯 動作統計:", (panel_x1 + 10, y), font, 0.7, (255, 255, 255), 2)
    y += 30
    
    for action, count in action_stats.most_common(5):
        color = COLOR_MAP.get(action, DEFAULT_COLOR)
        cv2.putText(frame, f"{action.upper()}: {count}", 
                   (panel_x1 + 10, y), font, 0.6, color, 1)
        y += 25
    
    # 回合資訊
    y += 20
    cv2.putText(frame, "🏆 回合分析:", (panel_x1 + 10, y), font, 0.7, (255, 255, 255), 2)
    y += 30
    cv2.putText(frame, f"Rallies: {rally_info['rallies']}", (panel_x1 + 10, y), font, 0.6, (255, 255, 0), 1)
    y += 25
    cv2.putText(frame, f"Avg Rally: {rally_info['avg_rally']:.1f}s", (panel_x1 + 10, y), font, 0.6, (255, 255, 0), 1)

def process_combined_analysis(args):
    """執行綜合分析"""
    print("🏐 綜合排球分析 - 球追蹤 + 動作識別")
    print("="*60)
    
    # 獲取視頻信息
    video_info = get_video_info(args.input_path)
    if not video_info:
        raise RuntimeError(f"無法開啟視頻: {args.input_path}")
    
    print(f"📹 視頻資訊: {video_info['width']}x{video_info['height']}, {video_info['fps']:.1f} FPS")
    print(f"⏱️  總時長: {video_info['duration']:.1f} 秒, {video_info['frame_count']} 幀")
    
    # 設備選擇
    device = 'cuda' if args.gpu and torch.cuda.is_available() else 'cpu'
    print(f"💻 使用設備: {device}")
    
    # 載入模型
    print("📦 載入模型...")
    action_model = YOLO(args.action_model)
    ball_model = YOLO(args.ball_model)
    
    # 開啟視頻
    cap = cv2.VideoCapture(args.input_path)
    
    # 輸出設置
    out_dir = os.path.dirname(args.output_path) or '.'
    os.makedirs(out_dir, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output_path, fourcc, video_info['fps'], 
                         (video_info['width'], video_info['height']))
    
    # 初始化變數
    frame_num = 0
    start_time = time.time()
    action_stats = Counter()
    ball_positions = deque(maxlen=args.trail_length)
    ball_detection_count = 0
    rally_info = {'rallies': 0, 'avg_rally': 0}
    trajectory_data = []
    
    print("🎬 開始綜合分析...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_num += 1
        current_time = time.time()
        elapsed_time = current_time - start_time
        current_fps = frame_num / elapsed_time if elapsed_time > 0 else 0
        
        # 動作識別
        action_results = action_model.predict(
            frame, conf=args.conf_action, verbose=False
        )
        
        # 球檢測
        ball_results = ball_model.predict(
            frame, conf=args.conf_ball, verbose=False
        )
        
        # 處理結果
        annotated = frame.copy()
        
        # 處理動作識別
        action_boxes = action_results[0].boxes
        if action_boxes is not None and len(action_boxes) > 0:
            xyxy = action_boxes.xyxy.detach().cpu().numpy()
            cls_ids = action_boxes.cls.detach().cpu().numpy()
            confs = action_boxes.conf.detach().cpu().numpy()
            
            for (x1, y1, x2, y2), cls_id, conf in zip(xyxy, cls_ids, confs):
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                cls_name = CLASS_NAMES.get(int(cls_id), 'Unknown')
                color = COLOR_MAP.get(cls_name, DEFAULT_COLOR)
                
                # 繪製動作邊界框
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 0), 2)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                
                # 繪製標籤
                label = f"{cls_name} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                bg_x1 = x1
                bg_y1 = max(int(y1 - th - 10), 0)
                bg_x2 = x1 + tw + 10
                bg_y2 = y1
                
                cv2.rectangle(annotated, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
                cv2.putText(annotated, label, (x1 + 5, y1 - 8), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                action_stats[cls_name] += 1
        
        # 處理球檢測和追蹤
        ball_boxes = ball_results[0].boxes
        annotated = draw_ball_detection(annotated, ball_boxes, ball_positions)
        if ball_boxes is not None and len(ball_boxes) > 0:
            ball_detection_count += 1
        
        # 繪製球軌跡
        annotated = draw_ball_trajectory(annotated, ball_positions, args.trail_length)
        
        # 保存軌跡數據
        if args.save_trajectory and ball_positions[-1] is not None:
            trajectory_data.append({
                'frame': frame_num,
                'time': frame_num / video_info['fps'],
                'position': ball_positions[-1]
            })
        
        # 繪製資訊面板
        if args.show_stats:
            draw_combined_panel(annotated, frame_num, current_fps, action_stats, 
                              ball_detection_count, rally_info)
        
        # 寫入輸出
        out.write(annotated)
        
        # 進度顯示
        if frame_num % 100 == 0:
            progress = (frame_num / video_info['frame_count']) * 100
            print(f"📈 進度: {progress:.1f}% ({frame_num}/{video_info['frame_count']}) - FPS: {current_fps:.1f}")
    
    # 清理資源
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    # 保存軌跡數據
    if args.save_trajectory and trajectory_data:
        trajectory_file = args.output_path.replace('.mp4', '_trajectory.json')
        with open(trajectory_file, 'w') as f:
            json.dump(trajectory_data, f, indent=2)
        print(f"📊 軌跡數據已保存: {trajectory_file}")
    
    # 最終統計
    total_time = time.time() - start_time
    avg_fps = frame_num / total_time if total_time > 0 else 0
    
    print("\n" + "="*60)
    print("🎉 綜合分析完成!")
    print(f"📁 輸出文件: {args.output_path}")
    print(f"⏱️  總時間: {total_time:.2f} 秒")
    print(f"📊 平均FPS: {avg_fps:.2f}")
    print(f"🏐 球檢測次數: {ball_detection_count}")
    print(f"🎯 動作統計:")
    for action, count in action_stats.most_common():
        print(f"   {action.upper()}: {count} 次")
    print("="*60)

if __name__ == "__main__":
    args = parse_arguments()
    process_combined_analysis(args)
