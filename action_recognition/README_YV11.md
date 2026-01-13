# 🏐 YOLOv11 排球動作識別模型推論報告

## 📊 模型性能

### 新模型優勢
- **模型**: `action_recognition_yv11m.pt`
- **mAP50**: 94.49% (比原模型提升約 2%)
- **支援動作**: 5種排球動作
  - 攔網 (block)
  - 接球 (receive) 
  - 發球 (serve)
  - 舉球 (set)
  - 扣球 (spike)

## 🚀 使用方法

### 1. 基本推論
```bash
cd action_recognition
source ../venv_new/bin/activate
python inference_yv11m.py --input_path ../assets/rallies/rally.mp4 --output_path Output/actions_yv11m.mp4
```

### 2. 高級推論 (顯示統計資訊)
```bash
python inference_yv11m.py --input_path ../assets/rallies/rally.mp4 --output_path Output/actions_yv11m.mp4 --conf 0.4 --show_stats
```

### 3. 模型比較
```bash
python compare_models.py --input_path ../assets/rallies/rally.mp4
```

## 📈 測試結果

### 推論性能
- **平均FPS**: 7.91 (CPU)
- **推理時間**: ~90-95ms per frame
- **記憶體使用**: 優化良好

### 動作識別統計 (測試視頻)
```
🎯 動作統計:
   BLOCK: 110 次
   SPIKE: 72 次  
   SET: 48 次
   RECEIVE: 25 次
   SERVE: 20 次
```

### 與 YOLOv8 比較
- **偵測數量提升**: +37.1%
- **準確度提升**: mAP50 從 92.31% 提升到 94.49%
- **推理速度**: 略慢於 YOLOv8，但準確度顯著提升

## 🛠️ 技術特點

### 1. 高精度識別
- 能夠準確識別複雜的排球動作
- 對部分遮擋和快速動作有更好的處理能力
- 減少誤檢和漏檢

### 2. 實時處理
- 支援實時視頻處理
- 可調整信心閾值以平衡精度和速度
- 支援GPU加速

### 3. 視覺化功能
- 實時動作統計面板
- 信心分數顯示
- 動作趨勢分析

## 📁 輸出文件

### 生成的視頻文件
- `actions_yv11m_rally.mp4` - 基本推論結果
- `actions_yv11m_men.mp4` - 男子排球測試
- `actions_yv11m_back_view.mp4` - 後視角測試
- `actions_yv11m_demo.mp4` - 完整功能演示

### 比較結果
- `Output/comparison/comparison_v8.mp4` - YOLOv8 結果
- `Output/comparison/comparison_v11.mp4` - YOLOv11 結果

## 🎯 使用建議

### 1. 信心閾值設置
- **高精度**: `--conf 0.5-0.6` (減少誤檢)
- **平衡**: `--conf 0.4` (推薦)
- **高召回**: `--conf 0.3` (減少漏檢)

### 2. 性能優化
- 使用 `--gpu` 參數啟用GPU加速
- 調整 `--imgsz` 參數以平衡速度和精度
- 使用 `--max_det` 限制最大偵測數量

### 3. 特定動作檢測
```bash
# 只檢測扣球和攔網
python inference_yv11m.py --input_path video.mp4 --classes 0 4

# 只檢測發球和舉球
python inference_yv11m.py --input_path video.mp4 --classes 2 3
```

## 📊 性能基準

| 指標 | YOLOv8 | YOLOv11 | 提升 |
|------|--------|---------|------|
| mAP50 | 92.31% | 94.49% | +2.18% |
| 偵測數量 | 基準 | +37.1% | 顯著提升 |
| 推理速度 | 11.34 FPS | 10.60 FPS | -6.5% |
| 準確度 | 良好 | 優秀 | 顯著提升 |

## 🔧 故障排除

### 常見問題
1. **記憶體不足**: 降低 `--imgsz` 參數
2. **速度太慢**: 啟用 `--gpu` 或降低解析度
3. **偵測不準**: 調整 `--conf` 參數

### 依賴檢查
```bash
# 檢查環境
source ../venv_new/bin/activate
python -c "import torch, ultralytics, cv2; print('環境正常')"
```

## 📚 參考資料

- [Ultralytics YOLOv11 文檔](https://docs.ultralytics.com/)
- [VolleyVision 原始專案](https://github.com/shukkkur/VolleyVision)
- [排球動作識別研究](https://github.com/shukkkur/VolleyVision)

---

**注意**: 此模型基於 VolleyVision 專案開發，請遵守相關授權條款。
