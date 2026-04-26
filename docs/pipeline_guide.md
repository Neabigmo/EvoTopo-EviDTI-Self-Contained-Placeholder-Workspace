# 闭环使用说明

## 1. 最短路径

如果你只想验证项目是否闭环，直接运行：

```bash
python github/run.py run-demo-pipeline --task-name smoke_demo --epochs 2 --overwrite
```

## 2. 分步运行

### 2.1 生成占位数据与占位权重

```bash
python github/run.py bootstrap-placeholders --task-name bootstrap_demo --overwrite
```

### 2.2 生成四种划分

```bash
python github/run.py prepare-splits --task-name split_demo --overwrite
```

### 2.3 构建特征

```bash
python github/run.py build-features --task-name feature_demo --overwrite
```

### 2.4 训练模型

```bash
python github/run.py train-model --task-name train_demo --strategy random --epochs 3
```

### 2.5 评估模型

```bash
python github/run.py evaluate-model --task-name eval_demo --checkpoint-path github/checkpoints/training/train_demo/best.pt --strategy random
```

### 2.6 生成推理结果

```bash
python github/run.py predict-samples --task-name infer_demo --checkpoint-path github/checkpoints/training/train_demo/best.pt --strategy random
```

## 3. 关键内部文件

- 原始目录：`github/data/raw/placeholder_demo/`
- 划分目录：`github/data/processed/splits/`
- 特征目录：`github/data/processed/features/`
- 占位权重：`github/data/interim/placeholder_demo/placeholder_backbone.pt`
- 训练 checkpoint：`github/checkpoints/training/<task>/`

## 4. 产物位置

- `log/<功能名>/<任务名>/`
- `result/<功能名>/<任务名>/`
- `report/<功能名>/<任务名>/`
- `tensorboard/<功能名>/<任务名>/`
- `checkpoints/<功能名>/<任务名>/`
- `mapping/<功能名>/<任务名>/`

## 5. 适用场景

这个新工程适合：

- 对外展示一个结构清晰的闭环项目
- 后续逐步把占位数据替换成真实数据
- 后续逐步把 surrogate 模型替换成真实版本

它不适合直接当作真实实验结果仓库，因为当前资产和权重均为占位版本。
