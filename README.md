# 晶圆缺陷识别课程设计提交

本仓库是课程设计作业提交包。最重要的交付文件放在根目录：

- `晶圆缺陷识别课程设计报告.pdf`：课程设计报告终版；
- `晶圆缺陷识别项目PPT.pptx`：答辩 PPT；
- `晶圆缺陷识别项目PPT的pdf版.pdf`：PPT 的 PDF 版本。

同时保留复现实验所需的必要源码、依赖说明、数据放置说明、报告插图和轻量参考结果，便于核验报告中的实验流程与指标。

本仓库包含：

- 主方案：批次安全的五折 Swin-Large 与 77 维几何特征融合；
- 增强 CNN 辅助主方案：在主方案基础上增加轻量 WaferCNN、CNN TTA8 和高置信伪标签几何分支；
- 补充方案：官方 Training/Test 协议下的 Swin-Large、几何融合和 DINOv2-Giant；
- 中文报告 PDF 与答辩 PPT；
- 报告插图及可复现生成脚本；
- 已完成实验的轻量参考结果；
- 完整依赖与数据放置说明。

模型权重、训练缓存、日志、LaTeX 源码和 WM-811K 数据集未提交到仓库。实验可按下方说明重新训练。

## 目录结构

```text
WM811K_USTC/
├── README.md
├── 晶圆缺陷识别课程设计报告.pdf
├── 晶圆缺陷识别项目PPT.pptx
├── 晶圆缺陷识别项目PPT的pdf版.pdf
├── reproducibility/
│   ├── requirements.txt
│   ├── environment.yml
│   └── verify_package.py
├── figures/
├── scripts/
│   └── make_report_figures.py
├── dataset/
│   └── README.md
├── main_method/
│   ├── configs/
│   ├── scripts/
│   └── src/
├── supplementary_experiment/
│   ├── configs/
│   ├── scripts/
│   └── src/
└── reference_results/
```

## 1. 准备数据

按照 [dataset/README.md](dataset/README.md) 下载数据，并将文件放到：

```text
dataset/LSWMD.pkl
```

## 2. 创建环境

推荐使用 Python 3.11。

```bash
conda create -n wafer-defect python=3.11 -y
conda activate wafer-defect
```

也可使用仓库提供的环境文件：

```bash
conda env create -f reproducibility/environment.yml
conda activate wafer-defect
```

如果使用 NVIDIA CUDA 12.8，可先安装对应 PyTorch：

```bash
pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
```

再安装其余依赖：

```bash
pip install -r reproducibility/requirements.txt
```

其他 CUDA 版本或 CPU 环境请使用 PyTorch 官方提供的对应安装命令。

运行轻量检查：

```bash
python reproducibility/verify_package.py
```

### 2.1 重新生成报告插图

报告中的图片已经生成在 `figures/` 下。如需根据 `reference_results/` 重新生成 PNG/SVG：

```bash
python scripts/make_report_figures.py
```

该脚本只依赖轻量参考结果，不需要模型 checkpoint 或 `dataset/LSWMD.pkl`。

## 3. 复现主方案

主方案会：

1. 将全部有标签数据按 `lotName` 分成 80% 开发集和 20% 封存集；
2. 在开发集进行五折分层分组训练；
3. 训练 Swin-Large、LightGBM 和 ExtraTrees；
4. 使用 OOF 概率搜索融合决策；
5. 将锁定决策一次性应用到封存集。

运行：

```bash
cd main_method
bash scripts/run_strict_holdout_v3.sh
```

也可指定 Python、数据和输出目录：

```bash
PYTHON_BIN=/path/to/python \
DATA=/path/to/LSWMD.pkl \
bash scripts/run_strict_holdout_v3.sh outputs/course_strict_holdout_v3
```

主实验需要训练五个约 1.95 亿参数的 Swin-Large，耗时和磁盘占用较大。预训练权重会由 `timm` 自动下载。

结果位于：

```text
main_method/outputs/course_strict_holdout_v3/report/
```

### 3.1 复现最终增强融合版本

增强融合版本会复用主方案已经生成的 split、Swin-Large OOF/holdout 概率和几何分支概率，再额外训练五折轻量 `WaferCNN`，生成 CNN TTA8 概率源，并用高置信无标签样本增强几何分支：

```bash
cd main_method
bash scripts/run_enhanced_cnn_aux_fusion.sh outputs/course_cnn_aux_v1
```

如果只需要复现基础 CNN 分支，可运行：

```bash
cd main_method
bash scripts/run_cnn_aux_branch.sh outputs/course_cnn_aux_v1
```

断点续跑版本：

```bash
cd main_method
bash scripts/launch_cnn_aux_resumable.sh outputs/course_cnn_aux_v1
```

基础 CNN 分支默认将 CNN 融合权重限制在 0.5% 到 3%；最终增强融合版本会在 OOF 上重新选择七个概率源的融合权重：

```text
CNN_FLOOR=0.005
CNN_CAP=0.03
```

如果主方案输出目录不是默认位置，可以指定：

```bash
BASE_ROOT=/path/to/course_strict_holdout_v3 \
bash scripts/run_cnn_aux_branch.sh outputs/course_cnn_aux_v1
```

最终增强融合结果位于：

```text
main_method/outputs/course_cnn_aux_v1/report/
```

## 4. 复现补充方案

### 4.1 数据检查

```bash
cd supplementary_experiment
python scripts/inspect_dataset.py
```

### 4.2 官方划分 Swin-Large

```bash
python scripts/train.py --config configs/swin_large_224_maxacc.yaml
```

该命令使用官方 Training 训练，并在官方 Test 上生成结果。

若要一键运行 Swin、几何模型、概率导出和融合：

```bash
bash scripts/run_swin_geo_official.sh
```

### 4.3 几何 ExtraTrees

```bash
python scripts/train_geometric_calibrator.py \
  --data ../dataset/LSWMD.pkl \
  --out-dir outputs/geometric_calibrator_split42 \
  --n-jobs 32 \
  --forest-jobs -1 \
  --trees 800 \
  --val-ratio 0.1 \
  --seed 42
```

### 4.4 生成验证集和测试集概率

```bash
python scripts/evaluate_ensemble.py \
  --checkpoints outputs/swin_large_224_maxacc/best.pth \
  --data ../dataset/LSWMD.pkl \
  --split val \
  --out-dir outputs/prob_cache/swin_large_224_maxacc \
  --batch-size 32 --workers 16 --tta 8

python scripts/evaluate_ensemble.py \
  --checkpoints outputs/swin_large_224_maxacc/best.pth \
  --data ../dataset/LSWMD.pkl \
  --split test \
  --out-dir outputs/prob_cache/swin_large_224_maxacc \
  --batch-size 32 --workers 16 --tta 8

python scripts/evaluate_ensemble.py \
  --geometric-calibrator \
    outputs/geometric_calibrator_split42/geometric_calibrator.pkl \
  --data ../dataset/LSWMD.pkl \
  --split val \
  --out-dir outputs/prob_cache/geometric_split42 \
  --geometric-jobs 32

python scripts/evaluate_ensemble.py \
  --geometric-calibrator \
    outputs/geometric_calibrator_split42/geometric_calibrator.pkl \
  --data ../dataset/LSWMD.pkl \
  --split test \
  --out-dir outputs/prob_cache/geometric_split42 \
  --geometric-jobs 32
```

### 4.5 融合 Swin 与几何概率

```bash
python scripts/fuse_prediction_csvs.py \
  --val-predictions \
    swin=outputs/prob_cache/swin_large_224_maxacc/val/predictions.csv \
    geo=outputs/prob_cache/geometric_split42/val/predictions.csv \
  --test-predictions \
    swin=outputs/prob_cache/swin_large_224_maxacc/test/predictions.csv \
    geo=outputs/prob_cache/geometric_split42/test/predictions.csv \
  --out-dir outputs/fusion_swin_geo_accuracy_grid_temp \
  --metric accuracy \
  --weight-grid-steps 1001 \
  --weight-samples 0 \
  --calibrate-temperature \
  --seed 42
```

### 4.6 DINOv2-Giant

```bash
python scripts/train.py --config configs/dinov2_giant_518_full.yaml
```

DINOv2-Giant 约有 11.36 亿参数，原实验最大显存约 21.2 GB，完整 checkpoint 约 4.55 GB。显存不足时不建议运行该补充实验。

## 5. 参考结果

`reference_results/` 保存最终指标、分类报告、混淆矩阵、融合参数和训练配置，不包含大体积逐样本预测及模型权重。

最终增强融合封存集结果：

```text
Accuracy    98.4908%
Macro-F1    93.0466%
Weighted-F1 98.4784%
```

原三分支锁定融合消融结果：

```text
Accuracy    98.4417%
Macro-F1    92.6615%
Weighted-F1 98.4226%
```

补充方案官方 Test：

```text
Swin-Large + Geometry
Accuracy 97.1095%
Macro-F1 78.5929%

DINOv2-Giant
Accuracy 96.8683%
Macro-F1 77.5822%
```

## 6. 重要口径说明

主方案将全部有标签样本重新按 `lotName` 分组，衡量新批次泛化能力；补充方案遵循数据集官方 Training/Test 划分。两套结果使用不同测试集，不能直接进行数值排名。

详细方法、消融实验、结果分析和答辩内容见根目录中的报告 PDF 与 PPT。
