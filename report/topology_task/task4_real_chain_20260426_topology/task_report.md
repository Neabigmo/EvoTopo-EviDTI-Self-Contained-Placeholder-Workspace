# 任务报告: task4_real_chain_20260426_topology

## 1. 任务目标
- 本任务负责通过统一 CLI 构建、校验或汇总 `topology_task` 产物，并把运行过程与结果归档到项目规范目录。
- 输入包括 `multi_conf_pose` 样本目录、已有映射文件与 topology 配置；输出包括 stage2 样本包、日志、结果摘要、映射索引与报告。
- 成功标准是命令从 `run.py` 统一进入，长任务具备全局与阶段级进度展示，且 `log/result/mapping/report` 都能按任务名落盘。

## 2. 代码结构
- `run.py` 负责统一注册 `topology` 子命令。
- `code/topology_task/cli.py` 负责参数解析、任务归档目录初始化、命令调度与结果回写。
- `code/topology_task/workflow.py` 负责样本发现、stage1/stage2 计算、PH 构建、校验与运行日志。
- `code/topology_task/io/discovery.py` 负责从 `multi_conf_pose` 目录解析样本、receptor、pose 与标签元信息。
- `code/topology_task/io/mapping.py` 负责生成 topology 输入输出映射索引。
- `code/common/progress.py` 负责多层次命令行进度展示，并在非交互环境自动降频。

## 3. 数学解释
- 对每个样本，系统按 receptor 构象与 pose 组合构造张量特征，形成 `R x P` 的批量表示，其中 `R` 是 receptor 构象数，`P` 是每个构象的 pose 数。
- 主样本包中保留 `T_grid`、`rho_grid`、`rhoLambda_grid`、`rhoW_grid` 等拓扑统计量，这些量用于描述局部相互作用在不同尺度下的结构响应。
- `pair.npz` 记录 pose 两两关系，例如 RMSD 差、潜在拓扑距离与 docking score gap，用于后续排序或对比学习任务。
- `token.npz` 将分子 SMILES 和蛋白序列离散化为 token id 序列，使序列模型可以和拓扑特征共享同一批样本索引。
- `ph_cache` 中的 persistent homology 特征用于把几何结构转成稳定的拓扑描述，便于后续模型感知连通性和孔洞等高阶结构信息。

## 4. 实验设置
- 子命令: `run`
- 配置文件: `/root/DTA/code/topology_task/default.yaml`
- stage2 输出目录: `/root/autodl-tmp/data/processed/topology_task/stage2_samples`
- batch cache 目录: `/root/autodl-tmp/data/processed/topology_task/batch_cache`
- PH cache 目录: `/root/autodl-tmp/data/processed/topology_task/ph_cache`
- 归档日志目录: `/root/DTA/log/topology_task/task4_real_chain_20260426_topology`
- 归档结果目录: `/root/DTA/result/topology_task/task4_real_chain_20260426_topology`
- 归档映射目录: `/root/DTA/mapping/topology_task/task4_real_chain_20260426_topology`
- 执行统计: success=1, skipped=0, failed=0
- 默认通过 `code/topology_task/default.yaml` 指向 `/root/autodl-tmp/data/processed/multi_conf_pose` 和 `/root/autodl-tmp/data/processed/topology_task`。
- 复现命令如下：

```bash
python /root/DTA/run.py topology run --task-name task4_real_chain_20260426_topology --config /root/DTA/code/topology_task/default.yaml --sample_id 10gs --max_samples 1 --workers 1 --force --rebuild --rebuild_ph --enable_ph --progress --detailed-progress
```

## 5. 结果分析
- `result` 目录保存结构化 JSON 结果，便于后续脚本聚合或回归检查。
- `mapping` 目录保存样本到 topology 产物的完整索引及说明文档，可直接作为训练/验证的数据对接入口。
- `log` 目录保存运行主日志、样本日志、错误日志与 summary，能够区分成功、跳过与失败情况。
- 当前任务是数据构建与归档流程，不直接产出监督学习指标；因此结果分析重点是产物完整性、路径可追溯性与执行稳定性。

## 6. 后续计划
- 若需要更细粒度的并行进度，可继续引入跨进程聚合回调，把多 worker 的样本内 receptor/pose 状态实时汇总到主进程。
- 可继续把 topology 结果摘要接入统一 reporting 模块，生成更适合审阅的 HTML/Markdown 对比报告。
- 可增加自动化测试，覆盖 CLI 解析、归档目录生成与映射字段完整性校验。
