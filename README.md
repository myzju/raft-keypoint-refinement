# RAFT Keypoint Refinement

一个面向关键区域光流精度的轻量实验项目：使用预训练 RAFT-Small 产生稠密光流，通过 ORB 检测关键点、Lucas–Kanade（LK）正反向一致性筛选可靠匹配，并在关键点邻域对 RAFT 结果进行局部校正。

项目受 FocusFlow 的“关键点导向光流估计”思想启发，但本实现是无需训练、适合 CPU 运行的验证性基线，并非 FocusFlow 的完整复现。

## 主要结果

固定参数在 KITTI 2015 全部 200 组训练图像上的结果：

| 评估区域 | RAFT EPE | 增强后 EPE | 相对变化 | RAFT Fl-all | 增强后 Fl-all |
|---|---:|---:|---:|---:|---:|
| 全部有效像素 | 13.131 | 13.103 | -0.22% | 41.37% | 40.98% |
| ORB 关键点 | 6.733 | 5.625 | **-16.45%** | 39.15% | **24.71%** |
| 图像边缘 | 11.077 | 11.007 | -0.63% | 39.41% | 38.45% |

ORB 区域在 200 张图像中的 181 张得到改善；逐图 EPE 变化的 95% Bootstrap 置信区间为 `[-1.307, -0.928] px`。

![EPE comparison](outputs/keypoint_optimized_200/epe_comparison.png)

![Paired changes](outputs/keypoint_optimized_200/paired_epe_change_histograms.png)

> 这些结果来自 KITTI 训练集本地评估，不是 KITTI 官方测试服务器成绩，也不应被解读为新的 SOTA 方法。

## 方法概览

```text
连续两帧图像
├── RAFT-Small ───────────────────────────→ 稠密光流
└── ORB关键点 → LK正向跟踪 → LK反向验证
                              ↓
                       可靠关键点光流
                              ↓
              局部高斯加权校正RAFT光流
                              ↓
                       增强后的稠密光流
```

最终固定参数：

- LK 正反向一致性阈值：`0.5 px`
- 局部影响半径：`3 px`
- 融合强度：`0.75`

## 仓库结构

```text
raft-keypoint-demo/
├── src/
│   ├── flow_model.py             # RAFT-Small推理和光流可视化
│   ├── keypoints.py              # ORB检测、LK跟踪、光流采样
│   ├── keypoint_refinement.py    # 可靠关键点局部校正
│   ├── metrics.py                # EPE、KITTI Fl-all和区域掩膜
│   ├── visualization.py          # 关键点与光流绘图
│   └── io_utils.py               # 图像读写
├── run_demo.py                   # 两组图片的基础演示
├── run_degradation.py            # 低照度、模糊和噪声稳定性实验
├── run_kitti_evaluation.py       # 原始RAFT的KITTI真值评估
├── run_keypoint_comparison.py    # RAFT与关键点增强对照实验
├── run_ablation.py               # 参数消融实验
├── analyze_full_experiment.py    # 配对统计和Bootstrap置信区间
├── verify_environment.py         # 环境与模型冒烟测试
├── test_metrics.py               # 指标单元测试
├── 实验总结.md                    # 完整中文实验报告
├── data/README.md                # 数据准备说明
└── outputs/                      # 仅跟踪轻量汇总结果
```

## 安装

建议使用 Python 3.13 和独立虚拟环境。本项目当前配置为 CPU 运行。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python verify_environment.py
```

Linux/macOS 激活方式：

```bash
source .venv/bin/activate
```

首次验证时，Torchvision可能需要下载预训练RAFT-Small权重。

## 数据准备

篮球演示素材和KITTI数据不随仓库发布。请根据 [data/README.md](data/README.md) 自行准备。

期望的KITTI结构：

```text
data/KittiFlow/training/
├── image_2/
│   ├── 000000_10.png
│   ├── 000000_11.png
│   └── ...
└── flow_occ/
    ├── 000000_10.png
    └── ...
```

## 运行实验

环境与指标测试：

```powershell
python verify_environment.py
python test_metrics.py
```

基础演示和图像退化实验：

```powershell
python run_demo.py
python run_degradation.py
```

50张KITTI基线评估与参数消融：

```powershell
python run_kitti_evaluation.py --samples 50 --output outputs/kitti_50
python run_ablation.py --samples 50 --split 30 --output outputs/ablation_50
```

固定参数的完整200张确认实验：

```powershell
python run_keypoint_comparison.py --samples 200 --fb-threshold 0.5 --radius 3 --strength 0.75 --output outputs/keypoint_optimized_200
python analyze_full_experiment.py
```

## 指标

- **EPE**：预测光流与真实光流之间的欧氏距离，越低越好。
- **Fl-all**：KITTI异常点比例；当EPE大于3像素且相对误差大于5%时，该像素被判为异常点。
- **评估区域**：全部有效真值像素、ORB关键点和Canny边缘区域。
- **汇总方法**：总体指标按区域有效像素数加权；稳定性使用逐图片配对Bootstrap分析。

## 局限性

- 使用通用预训练RAFT-Small和缩放后的`640×192`输入；
- 目前是推理阶段的传统方法融合，不是端到端可训练网络；
- 参数选择和确认实验均来自KITTI训练集，仍需跨数据集验证；
- 尚未验证对SLAM、目标跟踪或碰撞时间估计等下游指标的提升。

## License

项目代码使用 [MIT License](LICENSE)。数据集、预训练权重和第三方素材遵循各自的许可证。
