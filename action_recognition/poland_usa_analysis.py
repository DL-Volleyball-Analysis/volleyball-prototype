#!/usr/bin/env python3
"""
波蘭對美國排球比賽分析腳本
使用 YOLOv11 模型進行高精度動作識別
專為長視頻優化，支持分段處理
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

def parse_arguments():
    parser = argparse.ArgumentParser(description='波蘭對美國排球比賽分析 - YOLOv11 高精度模型')
    parser.add_argument('--input_path', required=True, help='輸入視頻路徑')
    parser.add_argument('--output_path', default='Output/poland_usa_analysis.mp4', help='輸出視頻路徑')
    parser.add_argument('--model', default='../models/action_recognition_yv11m.pt', 
                       help='動作識別模型路徑')
    parser.add_argument('--conf', type=float, default=0.4, help='信心閾值')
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
    parser.add_argument('--save_analysis', action='store_true', help='保存分析數據')
    parser.add_argument('--segment_length', type=int, default=300, help='分段處理長度(秒)')
    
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

def draw_analysis_panel(frame, frame_num, fps, action_stats, rally_stats, match_info):
    """繪製比賽分析面板"""
    h, w, _ = frame.shape
    panel_w = 450
    panel_x1 = w - panel_w
    
    # 半透明背景
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x1, 0), (w, h), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    y = 30
    
    # 標題
    cv2.putText(frame, "🏐 波蘭 vs 美國", (panel_x1 + 10, y), font, 0.9, (255, 255, 255), 2)
    y += 40
    cv2.putText(frame, "YOLOv11 高精度分析", (panel_x1 + 10, y), font, 0.7, (0, 255, 0), 2)
    y += 30
    
    # 性能資訊
    cv2.putText(frame, f"Frame: {frame_num}", (panel_x1 + 10, y), font, 0.6, (200, 200, 200), 1)
    y += 25
    cv2.putText(frame, f"FPS: {fps:.1f}", (panel_x1 + 10, y), font, 0.6, (200, 200, 200), 1)
    y += 25
    cv2.putText(frame, f"Time: {frame_num/fps/60:.1f}min", (panel_x1 + 10, y), font, 0.6, (200, 200, 200), 1)
    y += 40
    
    # 動作統計
    cv2.putText(frame, "🎯 動作統計:", (panel_x1 + 10, y), font, 0.7, (255, 255, 255), 2)
    y += 30
    
    for action, count in action_stats.most_common(5):
        color = COLOR_MAP.get(action, DEFAULT_COLOR)
        cv2.putText(frame, f"{action.upper()}: {count}", 
                   (panel_x1 + 10, y), font, 0.6, color, 1)
        y += 25
    
    # 回合統計
    y += 20
    cv2.putText(frame, "🏆 回合分析:", (panel_x1 + 10, y), font, 0.7, (255, 255, 255), 2)
    y += 30
    cv2.putText(frame, f"Total Actions: {sum(action_stats.values())}", (panel_x1 + 10, y), font, 0.6, (255, 255, 0), 1)
    y += 25
    cv2.putText(frame, f"Avg per min: {sum(action_stats.values())/(frame_num/fps/60):.1f}", (panel_x1 + 10, y), font, 0.6, (255, 255, 0), 1)

def process_match_analysis(args):
    """處理比賽分析"""
    print("🏐 波蘭 vs 美國 排球比賽分析")
    print("="*60)
    
    # 獲取視頻信息
    video_info = get_video_info(args.input_path)
    if not video_info:
        raise RuntimeError(f"無法開啟視頻: {args.input_path}")
    
    print(f"📹 視頻資訊: {video_info['width']}x{video_info['height']}, {video_info['fps']:.1f} FPS")
    print(f"⏱️  總時長: {video_info['duration']/60:.1f} 分鐘, {video_info['frame_count']} 幀")
    
    # 設備選擇
    device = 'cuda' if args.gpu and torch.cuda.is_available() else 'cpu'
    print(f"💻 使用設備: {device}")
    
    # 載入模型
    print("📦 載入 YOLOv11 模型...")
    model = YOLO(args.model)
    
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
    rally_stats = {'rallies': 0, 'current_rally': 0}
    match_info = {'total_actions': 0}
    analysis_data = []
    
    print("🎬 開始比賽分析...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_num += 1
        current_time = time.time()
        elapsed_time = current_time - start_time
        current_fps = frame_num / elapsed_time if elapsed_time > 0 else 0
        
        # 動作識別推理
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
        
        # 處理偵測結果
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
                match_info['total_actions'] += 1
            
            # 保存分析數據
            if args.save_analysis:
                analysis_data.append({
                    'frame': frame_num,
                    'time': frame_num / video_info['fps'],
                    'actions': frame_actions,
                    'total_actions': sum(action_stats.values())
                })
        
        # 繪製分析面板
        if args.show_stats:
            draw_analysis_panel(annotated, frame_num, current_fps, action_stats, 
                              rally_stats, match_info)
        
        # 寫入輸出視頻
        out.write(annotated)
        
        # 進度顯示
        if frame_num % 1000 == 0:  # 每1000幀顯示一次
            progress = (frame_num / video_info['frame_count']) * 100
            print(f"📈 進度: {progress:.1f}% ({frame_num}/{video_info['frame_count']}) - FPS: {current_fps:.1f}")
            print(f"   🎯 已檢測動作: {sum(action_stats.values())} 次")
    
    # 清理資源
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    # 保存分析數據
    if args.save_analysis and analysis_data:
        analysis_file = args.output_path.replace('.mp4', '_analysis.json')
        with open(analysis_file, 'w') as f:
            json.dump({
                'video_info': video_info,
                'analysis_data': analysis_data,
                'final_stats': dict(action_stats),
                'match_summary': match_info
            }, f, indent=2)
        print(f"📊 分析數據已保存: {analysis_file}")
    
    # 最終統計
    total_time = time.time() - start_time
    avg_fps = frame_num / total_time if total_time > 0 else 0
    
    print("\n" + "="*60)
    print("🎉 比賽分析完成!")
    print(f"📁 輸出文件: {args.output_path}")
    print(f"⏱️  總時間: {total_time/60:.1f} 分鐘")
    print(f"📊 平均FPS: {avg_fps:.2f}")
    print(f"🎯 動作統計:")
    for action, count in action_stats.most_common():
        print(f"   {action.upper()}: {count} 次")
    print(f"📈 總動作數: {sum(action_stats.values())}")
    print(f"⏱️  平均每分鐘: {sum(action_stats.values())/(video_info['duration']/60):.1f} 次")
    print("="*60)

if __name__ == "__main__":
    args = parse_arguments()
    process_match_analysis(args)
