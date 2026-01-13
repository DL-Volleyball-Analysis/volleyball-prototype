#!/usr/bin/env python3
"""
模型比較腳本 - 比較 YOLOv8 和 YOLOv11 模型的性能
"""

import os
import cv2
import torch
import argparse
from ultralytics import YOLO
import time
from collections import Counter
import numpy as np

import warnings
warnings.filterwarnings("ignore")

def compare_models(input_path, output_dir="Output/comparison"):
    """比較兩個模型的性能"""
    
    print("🔍 排球動作識別模型比較")
    print("="*60)
    
    # 模型路徑
    model_v8 = "../models/action_recognition_yv8.pt"
    model_v11 = "../models/action_recognition_yv11m.pt"
    
    # 創建輸出目錄
    os.makedirs(output_dir, exist_ok=True)
    
    # 載入視頻
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟視頻: {input_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📹 視頻資訊: {frame_w}x{frame_h}, {fps:.1f} FPS, {total_frames} 幀")
    
    # 載入模型
    print("\n📦 載入模型...")
    model_v8_obj = YOLO(model_v8)
    model_v11_obj = YOLO(model_v11)
    
    # 設置輸出視頻
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_v8 = cv2.VideoWriter(f"{output_dir}/comparison_v8.mp4", fourcc, fps, (frame_w, frame_h))
    out_v11 = cv2.VideoWriter(f"{output_dir}/comparison_v11.mp4", fourcc, fps, (frame_w, frame_h))
    
    # 統計變數
    stats_v8 = Counter()
    stats_v11 = Counter()
    times_v8 = []
    times_v11 = []
    
    print("\n🎬 開始比較處理...")
    
    frame_num = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_num += 1
        
        # YOLOv8 推理
        start_time = time.time()
        results_v8 = model_v8_obj.predict(frame, conf=0.4, verbose=False)
        time_v8 = time.time() - start_time
        times_v8.append(time_v8)
        
        # YOLOv11 推理
        start_time = time.time()
        results_v11 = model_v11_obj.predict(frame, conf=0.4, verbose=False)
        time_v11 = time.time() - start_time
        times_v11.append(time_v11)
        
        # 處理 YOLOv8 結果
        annotated_v8 = frame.copy()
        boxes_v8 = results_v8[0].boxes
        if boxes_v8 is not None and len(boxes_v8) > 0:
            cls_ids = boxes_v8.cls.detach().cpu().numpy()
            for cls_id in cls_ids:
                action = ['block', 'receive', 'serve', 'set', 'spike'][int(cls_id)]
                stats_v8[action] += 1
        
        # 處理 YOLOv11 結果
        annotated_v11 = frame.copy()
        boxes_v11 = results_v11[0].boxes
        if boxes_v11 is not None and len(boxes_v11) > 0:
            cls_ids = boxes_v11.cls.detach().cpu().numpy()
            for cls_id in cls_ids:
                action = ['block', 'receive', 'serve', 'set', 'spike'][int(cls_id)]
                stats_v11[action] += 1
        
        # 寫入輸出
        out_v8.write(annotated_v8)
        out_v11.write(annotated_v11)
        
        # 進度顯示
        if frame_num % 50 == 0:
            progress = (frame_num / total_frames) * 100
            print(f"📈 進度: {progress:.1f}% ({frame_num}/{total_frames})")
    
    # 清理資源
    cap.release()
    out_v8.release()
    out_v11.release()
    
    # 計算統計
    avg_time_v8 = np.mean(times_v8) * 1000  # 轉換為毫秒
    avg_time_v11 = np.mean(times_v11) * 1000
    fps_v8 = 1.0 / np.mean(times_v8)
    fps_v11 = 1.0 / np.mean(times_v11)
    
    # 輸出比較結果
    print("\n" + "="*60)
    print("📊 模型比較結果")
    print("="*60)
    
    print(f"\n🚀 YOLOv8 模型 (action_recognition_yv8.pt):")
    print(f"   ⏱️  平均推理時間: {avg_time_v8:.2f} ms")
    print(f"   📊 平均FPS: {fps_v8:.2f}")
    print(f"   🎯 動作統計:")
    for action, count in stats_v8.most_common():
        print(f"      {action.upper()}: {count} 次")
    
    print(f"\n🏆 YOLOv11 模型 (action_recognition_yv11m.pt):")
    print(f"   ⏱️  平均推理時間: {avg_time_v11:.2f} ms")
    print(f"   📊 平均FPS: {fps_v11:.2f}")
    print(f"   🎯 動作統計:")
    for action, count in stats_v11.most_common():
        print(f"      {action.upper()}: {count} 次")
    
    # 性能提升計算
    speed_improvement = (avg_time_v8 - avg_time_v11) / avg_time_v8 * 100
    detection_improvement = (sum(stats_v11.values()) - sum(stats_v8.values())) / max(sum(stats_v8.values()), 1) * 100
    
    print(f"\n📈 性能提升:")
    print(f"   🚀 推理速度提升: {speed_improvement:.1f}%")
    print(f"   🎯 偵測數量變化: {detection_improvement:+.1f}%")
    
    print(f"\n📁 輸出文件:")
    print(f"   YOLOv8: {output_dir}/comparison_v8.mp4")
    print(f"   YOLOv11: {output_dir}/comparison_v11.mp4")
    print("="*60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='比較 YOLOv8 和 YOLOv11 模型性能')
    parser.add_argument('--input_path', required=True, help='輸入視頻路徑')
    parser.add_argument('--output_dir', default='Output/comparison', help='輸出目錄')
    
    args = parser.parse_args()
    compare_models(args.input_path, args.output_dir)
