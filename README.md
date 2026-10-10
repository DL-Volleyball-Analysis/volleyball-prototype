> **Archived.** Part of the NTOU senior capstone *Volleyball Match Analysis System Based on Deep Learning*.
> Ongoing work is in [volleyball-analysis](https://github.com/DL-Volleyball-Analysis/volleyball-analysis); this repository is kept read-only as the record of the capstone version.

# Capstone: Volleyball Prototype | 排球分析原型

The team's first experiments, adapted from [VolleyVision](https://github.com/shukkkur/VolleyVision) (shukkkur):
ball detection and tracking, player detection, sliding-window action recognition and court segmentation, run
module by module on sample rallies. It was replaced by the capstone web app and, later, by volleyball-analysis.

## Modules
| Folder | What it does | Upstream figure* |
|---|---|---|
| `volleyball_detection/` | YOLOv7-tiny ball detection with DaSiamRPN tracking | mAP@0.5 74.1% |
| `player_detection/` | YOLOv8m player detection | mAP@0.5 97.2% |
| `action_recognition/` | YOLOv8m actions (block, defense, serve, set, spike), sliding window | mAP@0.5 92.3% |
| `court_detection/` | Roboflow court segmentation | mIoU 97.2% |
| `utils/`, `config.py`, `analysis.py`, `enhanced_combined_analysis.py` | shared helpers and a combined run | |

\*Figures reported by the VolleyVision project for its own models and data; the team did not re-measure them.

Sample videos (`assets/`) and model weights (`models/`) were removed from the latest version to keep the repository light; they remain in the history at
[`92da78f`](https://github.com/DL-Volleyball-Analysis/volleyball-prototype/tree/92da78f).

See [REFERENCES.md](REFERENCES.md) for citations.

## Team
Liang Yu-Jia 梁祐嘉 (lead), Tsai Pei-Ying 蔡佩穎, Chung Chia-Hsin 鍾佳芯; advisor Professor Ting Pei-Yi 丁培毅.
Department of Computer Science and Engineering, National Taiwan Ocean University.
