# EvoTopo-EviDTI Self-Contained Placeholder Workspace

这是一个彻底自洽的 `github` 子项目版本，用来替代此前对外部数据目录、外部 split 资产和外部模型权重的依赖。

当前版本的设计原则：

- 不依赖 `github` 目录外的任何数据文件或模型权重
- 用内部占位数据和占位权重替代真实大文件
- 保留“数据准备 -> 划分 -> 特征构建 -> 训练 -> 评估 -> 推理”的完整闭环
- 保留 `PROJECT_RULES.md` 要求的统一 CLI 和产物归档规范

## 项目结构

- `run.py`：统一 CLI 入口
- `code/data_processing`：占位数据、四种划分、特征构建
- `code/modeling`：占位版 EvoTopo-EviDTI surrogate 模型
- `code/training`：训练逻辑与数据集
- `code/evaluation`：评估逻辑
- `code/inference`：推理逻辑
- `code/reporting`：一键闭环运行与工作区摘要
- `configs`：示例配置
- `docs`：架构说明与闭环使用说明
- `tests`：最小回归测试

## 一键闭环

```bash
python github/run.py run-demo-pipeline --task-name demo_run --epochs 2 --overwrite
```

这条命令会自动完成：

1. 生成占位原始数据和占位权重
2. 生成四种划分：`random`、`cold_prot`、`ligand`、`both`
3. 构建内部特征文件和 `feature_index.csv`
4. 训练占位 surrogate 模型
5. 评估测试集
6. 产出推理结果与总摘要

## 常用命令

```bash
python github/run.py --help
python github/run.py bootstrap-placeholders --help
python github/run.py prepare-splits --help
python github/run.py build-features --help
python github/run.py train-model --help
python github/run.py evaluate-model --help
python github/run.py predict-samples --help
python github/run.py workspace-summary --help
```

## 当前支持的划分

- `random`
- `cold_prot`
- `ligand`
- `both`

除了这四种，不再保留其他正式划分名。
