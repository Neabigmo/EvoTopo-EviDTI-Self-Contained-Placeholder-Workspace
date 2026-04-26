# github 自洽闭环重构任务报告

## 1. 任务目标

本任务的目标是重构 `github` 整个项目，不再保留原有复杂历史结构，而是建立一个：

- 结构清晰
- 完全自洽
- 不依赖 `github` 目录外任何文件
- 使用占位数据与占位权重
- 仍能完成前后闭环

的新项目。

成功标准：

- 默认命令只依赖 `github` 内部路径
- 项目可从零生成占位数据、划分、特征、权重和训练产物
- 可完成训练、评估和推理
- 文档、配置、测试和报告同步更新

## 2. 代码结构

重构后的主要结构：

- `run.py`：统一 CLI
- `code/common`：路径、IO、进度
- `code/data_processing`：占位数据、四种划分、特征构建
- `code/modeling`：占位 surrogate 模型
- `code/training`：训练与数据集
- `code/evaluation`：评估
- `code/inference`：推理
- `code/reporting`：一键闭环与摘要
- `configs`：示例配置
- `docs`：架构和使用说明
- `tests`：CLI、划分逻辑、前向形状测试

调用顺序：

1. `bootstrap-placeholders`
2. `prepare-splits`
3. `build-features`
4. `train-model`
5. `evaluate-model`
6. `predict-samples`
7. `run-demo-pipeline`

## 3. 数学解释

新项目中的模型是占位 surrogate 版本，不追求复刻真实 EvoTopo-EviDTI 的全部细节，而是保留其最核心的多分支思想：

- 蛋白 token 编码
- 药物 token 编码
- prior 统计向量
- topology 张量分支
- relation 矩阵分支
- evidence 向量分支

这些分支在融合后通过一个回归头输出标量亲和力预测。训练目标使用 MSE，评估指标至少包含 MAE 与 RMSE。

## 4. 实验设置

示例闭环命令：

```bash
python github/run.py run-demo-pipeline --task-name smoke_demo --epochs 2 --overwrite
```

占位资产位置：

- 原始数据：`github/data/raw/placeholder_demo/`
- 占位权重：`github/data/interim/placeholder_demo/placeholder_backbone.pt`
- 划分：`github/data/processed/splits/`
- 特征：`github/data/processed/features/`

产物归档：

- `result/<功能名>/<任务名>/`
- `mapping/<功能名>/<任务名>/`
- `checkpoints/<功能名>/<任务名>/`
- `report/<功能名>/<任务名>/`

## 5. 结果分析

重构后的关键结果：

- 默认运行已断绝对 `github` 外部文件的依赖
- 项目结构显著收敛，便于理解和交接
- 划分策略只保留四种：`random`、`cold_prot`、`ligand`、`both`
- 使用占位数据和占位权重仍能跑通训练、评估、推理闭环

局限：

- 当前数据和模型均为占位版本，不代表真实实验性能
- 当前 surrogate 模型只保留了工程闭环与多分支形态，不代表最终科研模型定义

## 6. 后续计划

- 后续可逐步把占位数据替换为真实数据
- 后续可逐步把 surrogate 模型替换为真实 EvoTopo-EviDTI 模型
- 若需要对外公开，可继续增加环境说明、许可证和更细的配置体系
