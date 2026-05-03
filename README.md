# ICIP AIGC Code Classification

Kaggle Competition: [ICIP AIG Coding 2026 Spring Classification](https://www.kaggle.com/competitions/icip-aig-coding-2026-spring-classification)

本项目面向 Kaggle 比赛 `ICIP AIG Coding 2026 Spring Classification`，任务是根据一段代码及其附加信息，判断该样本来自 `human` 还是 `ai`。仓库提供了从数据读取、特征构造、模型训练、推理到提交校验的完整流程，适合作为课程项目、比赛复现和二次开发的起点。

当前仓库同时保留了两类思路：

- `code-only`：只使用代码文本，适合作为更干净的 Transformer baseline。
- `metadata-fusion`：融合 `status / timestamp / numeric features`，更贴近实际比赛提分路线。

## 1. Repository At A Glance

这个仓库主要解决三件事：

1. 训练一个基于 CodeBERT 的 `human / ai` 二分类模型。
2. 支持把 metadata 作为结构化特征和文本前缀一起喂给模型。
3. 自动生成并校验 Kaggle 提交文件。

如果你是第一次接手这个仓库，建议先读下面三个文件：

1. [`configs/codebert_code_only.yaml`](configs/codebert_code_only.yaml)
2. [`src/aigc_detector/train.py`](src/aigc_detector/train.py)
3. [`src/aigc_detector/model.py`](src/aigc_detector/model.py)

## 2. Quick Start

### 2.1 Recommended Environment

推荐使用 Python `3.10` 或 `3.11`。本项目在作者本地实际跑分时使用过：

- Python `3.10.19`
- PyTorch `2.10.0+cu130`

如果你已经有一个可用的 Conda 环境，可以直接跳到安装依赖部分。

### 2.2 Install Dependencies

#### Option A: install everything from one file

```bash
pip install -r requirements.txt
```

#### Option B: install torch manually, then install the rest

如果你在 Windows / CUDA 环境中经常单独安装 PyTorch，建议这样做：

```bash
pip install torch
pip install -r requirements.no_torch.txt
```

说明：

- [`requirements.txt`](requirements.txt) 包含完整本地开发依赖。
- [`requirements.no_torch.txt`](requirements.no_torch.txt) 适合你已经手动装好了匹配当前机器的 `torch` 轮子。
- Notebook 分析所需的 `matplotlib`、`seaborn`、`jupyterlab`、`ipykernel` 也已经补充进去。

### 2.3 Prepare Data

本仓库默认假设比赛数据放在 `data/` 目录下：

```text
data/
├── train.json
├── val.json
├── test.json
└── submission_samples.csv
```

注意：

- 原始比赛数据默认 **不会** 上传到 GitHub。
- `.gitignore` 已经配置为忽略 `data/` 下的训练/验证/测试数据文件。
- 仅保留 `submission_samples.csv` 作为提交格式参考。

### 2.4 Run Training

#### 纯代码 baseline

```bash
python train.py --config configs/codebert_code_only.yaml
```

#### metadata 融合 baseline

```bash
python train.py --config configs/codebert_metadata.yaml
```

#### metadata 全开版本

```bash
python train.py --config configs/codebert_metadata_full.yaml
```

### 2.5 Run Inference

```bash
python predict.py \
  --config configs/codebert_metadata_full.yaml \
  --checkpoint outputs/codebert_metadata_full/best_model.pt \
  --input-file data/test.json \
  --output-file outputs/codebert_metadata_full/submission.csv
```

Windows PowerShell 单行版本：

```powershell
python predict.py --config configs/codebert_metadata_full.yaml --checkpoint outputs/codebert_metadata_full/best_model.pt --input-file data/test.json --output-file outputs/codebert_metadata_full/submission.csv
```

### 2.6 Validate Submission

```bash
python validate_submission.py --submission outputs/codebert_metadata_full/submission.csv --sample data/submission_samples.csv
```

## 3. Project Structure

```text
.
├── configs/
│   ├── codebert_code_only.yaml
│   ├── codebert_metadata.yaml
│   └── codebert_metadata_full.yaml
├── data/
│   └── submission_samples.csv
├── notebooks/
│   └── kaggle_report_template.ipynb
├── predict.py
├── README.md
├── requirements.txt
├── requirements.no_torch.txt
├── train.py
├── validate_submission.py
└── src/
    └── aigc_detector/
        ├── config.py
        ├── data.py
        ├── features.py
        ├── metrics.py
        ├── model.py
        ├── predict.py
        ├── submission.py
        ├── train.py
        └── utils.py
```

## 4. File Map: Where To Change What

这一节是给刚上手的同学看的。如果你想改某个功能，优先去下面对应文件找。

| 需求 | 首先看哪个文件 | 关键接口 |
| --- | --- | --- |
| 想直接开始训练 | [`train.py`](train.py) | root wrapper，实际入口在包内 `main()` |
| 想看完整训练流程 | [`src/aigc_detector/train.py`](src/aigc_detector/train.py) | `main`, `train_one_epoch`, `run_validation`, `infer_on_test` |
| 想改模型结构 / backbone / pooling / metadata 融合 | [`src/aigc_detector/model.py`](src/aigc_detector/model.py) | `AIGCTransformerClassifier`, `build_model`, `forward` |
| 想改数据读取和 batch 组装 | [`src/aigc_detector/data.py`](src/aigc_detector/data.py) | `read_jsonl`, `MetadataVocab`, `AIGCDataset`, `CodeCollator` |
| 想改文本和数值特征 | [`src/aigc_detector/features.py`](src/aigc_detector/features.py) | `normalize_code`, `extract_year`, `build_model_text`, `build_numeric_features` |
| 想改指标和阈值搜索 | [`src/aigc_detector/metrics.py`](src/aigc_detector/metrics.py) | `classification_metrics`, `search_best_threshold` |
| 想用 checkpoint 单独预测 | [`predict.py`](predict.py), [`src/aigc_detector/predict.py`](src/aigc_detector/predict.py) | `main` |
| 想改提交文件格式 / 校验逻辑 | [`validate_submission.py`](validate_submission.py), [`src/aigc_detector/submission.py`](src/aigc_detector/submission.py) | `write_submission`, `validate_submission_frame` |
| 想改 YAML 配置加载方式 | [`src/aigc_detector/config.py`](src/aigc_detector/config.py) | `load_config`, `save_config` |
| 想改随机种子、设备、日志写入 | [`src/aigc_detector/utils.py`](src/aigc_detector/utils.py) | `set_seed`, `resolve_device`, `move_batch_to_device`, `append_jsonl` |

## 5. Reading Order For Newcomers

如果你要快速理解这个项目，建议按下面顺序读：

1. [`configs/codebert_code_only.yaml`](configs/codebert_code_only.yaml)
2. [`train.py`](train.py)
3. [`src/aigc_detector/train.py`](src/aigc_detector/train.py)
4. [`src/aigc_detector/model.py`](src/aigc_detector/model.py)
5. [`src/aigc_detector/data.py`](src/aigc_detector/data.py)
6. [`src/aigc_detector/features.py`](src/aigc_detector/features.py)
7. [`src/aigc_detector/metrics.py`](src/aigc_detector/metrics.py)
8. [`src/aigc_detector/predict.py`](src/aigc_detector/predict.py)

这是因为：

- `train.py` 解释“训练是怎么跑起来的”
- `model.py` 解释“模型是怎么计算的”
- `data.py + features.py` 解释“数据是怎么变成模型输入的”
- `metrics.py + predict.py` 解释“怎么评估、怎么推理、怎么提交”

## 6. Data Format

训练/验证样本采用 JSON Lines 格式，每一行一般包含：

```json
{
  "id": "sample_xxx",
  "timestamp": "2024",
  "status": "AC",
  "code": "print('hello world')",
  "label": "human"
}
```

字段说明：

- `id`：样本唯一标识
- `timestamp`：时间戳或年份
- `status`：提交状态，例如 `AC / FAILED / Unknown`
- `code`：代码文本
- `label`：仅训练/验证集存在，取值为 `human` 或 `ai`

测试集通常不包含 `label`。

## 7. Training Pipeline

核心训练流程如下：

1. 从 YAML 配置读取路径、模型超参数和训练超参数。
2. 读取 `train / val / test` 数据。
3. 构建 `MetadataVocab`，把 `status` 和 `year` 编码成 id。
4. 使用 tokenizer 将代码文本转成 `input_ids / attention_mask`。
5. 根据配置决定是否融合 metadata：
   - 文本前缀方式
   - 结构化 embedding / numeric features 方式
6. 用 CodeBERT backbone 提取表示，再经过分类头输出 `human / ai` 概率。
7. 在验证集上搜索更优阈值，保存最佳 checkpoint。
8. 生成并校验 Kaggle 提交文件。

## 8. Configuration Files

### [`configs/codebert_code_only.yaml`](configs/codebert_code_only.yaml)

适合做最纯粹的 baseline：

- `use_metadata: false`
- 不把 `status / timestamp` 拼进文本
- 用来衡量“只靠代码本身”能到什么水平

### [`configs/codebert_metadata.yaml`](configs/codebert_metadata.yaml)

开启结构化 metadata 融合：

- `use_metadata: true`
- 但不把 `status / timestamp` 直接拼进输入文本

### [`configs/codebert_metadata_full.yaml`](configs/codebert_metadata_full.yaml)

当前最激进的比赛型配置：

- `use_metadata: true`
- `include_status_in_text: true`
- `include_timestamp_in_text: true`
- `epochs: 5`

如果你是为了快速复现比赛高分，优先从这个配置开始。

## 9. Important Modules In Detail

### 9.1 [`src/aigc_detector/train.py`](src/aigc_detector/train.py)

这是训练主控文件，最重要的几个函数：

- `parse_args()`：解析命令行参数
- `load_records()`：读取训练/验证/测试样本
- `build_class_weights()`：处理类别不平衡
- `train_one_epoch()`：完成一整个 epoch 的训练
- `run_validation()`：在验证集上推理并计算指标
- `infer_on_test()`：训练结束后生成测试集提交
- `main()`：把上面所有环节串起来

### 9.2 [`src/aigc_detector/model.py`](src/aigc_detector/model.py)

这是模型本体，关键点包括：

- `masked_mean_pool()`：对 token 表示做掩码平均池化
- `AIGCTransformerClassifier`：完整分类器
- `forward()`：前向传播主逻辑
- `freeze_backbone()` / `unfreeze_backbone()`：控制主干是否训练

### 9.3 [`src/aigc_detector/data.py`](src/aigc_detector/data.py)

这里解决“原始样本怎样进入模型”：

- `read_jsonl()`：从 JSONL 读记录
- `MetadataVocab`：构造 metadata 编码词表
- `AIGCDataset`：把单条记录转成模型输入字典
- `CodeCollator`：把多条样本 pad 成 batch

### 9.4 [`src/aigc_detector/features.py`](src/aigc_detector/features.py)

这里是特征工程中心：

- `normalize_code()`：统一换行、清理文本
- `extract_year()`：从 `timestamp` 提取年份
- `build_model_text()`：构造送入 tokenizer 的文本
- `build_numeric_features()`：构造数值特征

### 9.5 [`src/aigc_detector/metrics.py`](src/aigc_detector/metrics.py)

负责验证期的指标计算：

- `classification_metrics()`：计算 `accuracy / precision / recall / f1 / roc_auc`
- `search_best_threshold()`：搜索验证集上的最佳阈值

## 10. Outputs

训练完成后，`output_dir` 一般会生成：

- `best_model.pt`：最佳 checkpoint
- `metadata_vocab.json`：metadata 编码词表
- `tokenizer/`：保存下来的 tokenizer
- `metrics.jsonl`：每个 epoch 的验证结果
- `val_predictions.csv`：验证集预测结果
- `submission.csv`：测试集提交文件

这些内容默认被 `.gitignore` 忽略，不会误传到公开仓库。

## 11. Notebook And Report

仓库内提供了一个基础模板：

- [`notebooks/kaggle_report_template.ipynb`](notebooks/kaggle_report_template.ipynb)

建议在最终整理 Kaggle Notebook 时覆盖以下内容：

1. 数据清洗
2. 特征提取
3. 数据分析
4. 模型训练
5. 测试集预测生成
6. 你对 `human` 与 `ai` 代码差异的观察

## 12. Submission Rules

最终提交文件必须满足：

- 文件格式为 CSV
- 列名严格为 `id,label`
- `label` 只能取 `human` 或 `ai`

校验命令：

```bash
python validate_submission.py --submission outputs/codebert_metadata_full/submission.csv --sample data/submission_samples.csv
```

## 13. Practical Notes

- 当前比赛数据中的 metadata 信号非常强，尤其是 `timestamp -> year` 这条线。
- 因此，`metadata` 相关配置可能会远高于纯代码 baseline。
- 如果你想研究更“干净”的代码判别能力，请优先看 `code-only` 配置。
- 如果你是为了比赛得分，建议同时保留：
  - `code-only` 作为学术型对照
  - `metadata-full` 作为比赛型最优方案

## 14. GitHub Hygiene

为了安全公开仓库，当前 `.gitignore` 已额外处理：

- 忽略 `data/` 下的原始比赛数据
- 忽略 `outputs/`、模型权重、日志、缓存
- 忽略本地 IDE、虚拟环境和 notebook checkpoint

这意味着：

- 你可以把代码、配置、README、Notebook 模板放心上传到 GitHub
- 不会把比赛原始数据和本地训练产物一起误传

## 15. License And Usage

如果你准备公开此仓库，建议你再补充一个 `LICENSE` 文件，并根据课程/比赛要求决定是否公开完整实验结果与分析 Notebook。
