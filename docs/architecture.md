# 新架构说明

## 1. 目标

新 `github` 项目不再承担“历史真实工程镜像”的职责，而是承担“结构清晰、内部闭环、自带占位资产的演示项目”的职责。

## 2. 核心思想

旧版本的问题在于：

- 目录层次过深
- 逻辑来自多个历史实验分支
- 默认路径依赖外部数据与模型目录
- 需要用户自己拼接大量前置资产

新版本的思路是：

- 把数据闭环压缩成最少的五个功能区
- 每个区只保留对当前闭环必要的职责
- 所有默认路径都落在 `github` 自己的 `data/` 与产物目录下
- 用占位符资产代替真实大文件，但保留训练和推理接口

## 3. 模块划分

### 3.1 `code/data_processing`

负责三件事：

- 生成占位原始样本与占位权重
- 构建四种标准划分
- 构建可训练的特征文件与索引

### 3.2 `code/modeling`

负责占位版 EvoTopo-EviDTI surrogate 模型。

这个模型保留了多分支结构：

- 蛋白 token 分支
- 药物 token 分支
- prior 分支
- topology 分支
- relation 分支
- evidence 分支

它不试图复刻真实大模型的全部细节，但保留了“多源输入 -> 融合 -> 回归”的整体形态。

### 3.3 `code/training`

负责：

- 读取 `feature_index.csv`
- 训练 surrogate 模型
- 保存 best/latest checkpoint
- 输出验证集与测试集指标

### 3.4 `code/evaluation`

负责从 checkpoint 对指定 split 做独立评估。

### 3.5 `code/inference`

负责从 checkpoint 生成预测结果。

### 3.6 `code/reporting`

负责一键执行整个闭环，并写出总摘要。

## 4. 闭环顺序

1. `bootstrap-placeholders`
2. `prepare-splits`
3. `build-features`
4. `train-model`
5. `evaluate-model`
6. `predict-samples`
7. `run-demo-pipeline`

## 5. 与旧结构的根本区别

- 不再以“迁移旧代码”为核心，而是以“内部自洽可运行”为核心
- 不再默认引用外部 `run_index_csv / split_assignment / pdbbind / models` 目录
- 不再保留复杂历史模块树
- 不再要求真实大模型权重、真实三维数据、真实拓扑 sidecar 作为前置条件

## 6. 保留下来的范式价值

虽然使用的是占位符资产，但仍然保留了后续扩展到真实版本时最重要的工程范式：

- 统一 CLI
- 四种划分
- 明确的数据阶段目录
- 明确的产物归档目录
- 明确的任务报告机制
