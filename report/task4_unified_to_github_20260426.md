# Task4 统一落盘证据（2026-04-26）

## 目标
- 将 Task4 产物统一落盘到 `/root/DTA/github`：
  - 映射（mapping）
  - pose / 拓扑相关产物
  - 特征/embedding 索引产物
  - 训练日志与结果

## 已落盘目录（github 侧）
- `/root/DTA/github/mapping/data_mapping/task4_real_chain_20260426`
- `/root/DTA/github/mapping/data_processing/task4_real_chain_20260426_evotopo_map`
- `/root/DTA/github/mapping/topology_task/task4_real_chain_20260426_topology`
- `/root/DTA/github/mapping/topology_task/task4_real_chain_20260426_summary`
- `/root/DTA/github/mapping/training/task4_real_chain_20260426_train_smoke`
- `/root/DTA/github/result/data_mapping/task4_real_chain_20260426`
- `/root/DTA/github/result/data_processing/task4_real_chain_20260426_evotopo_map`
- `/root/DTA/github/result/topology_task/task4_real_chain_20260426_topology`
- `/root/DTA/github/result/topology_task/task4_real_chain_20260426_summary`
- `/root/DTA/github/result/training/task4_real_chain_20260426_train_smoke`
- `/root/DTA/github/log/data_processing/task4_real_chain_20260426_evotopo_map`
- `/root/DTA/github/log/topology_task/task4_real_chain_20260426_topology`
- `/root/DTA/github/log/topology_task/task4_real_chain_20260426_summary`
- `/root/DTA/github/log/training/task4_real_chain_20260426_train_smoke`
- `/root/DTA/github/report/topology_task/task4_real_chain_20260426_topology`
- `/root/DTA/github/report/topology_task/task4_real_chain_20260426_summary`
- `/root/DTA/github/report/training/task4_real_chain_20260426_train_smoke`
- `/root/DTA/github/tensorboard/data_processing/task4_real_chain_20260426_evotopo_map`
- `/root/DTA/github/tensorboard/topology_task/task4_real_chain_20260426_topology`
- `/root/DTA/github/tensorboard/topology_task/task4_real_chain_20260426_summary`
- `/root/DTA/github/tensorboard/training/task4_real_chain_20260426_train_smoke`
- `/root/DTA/github/data/autodl_tmp_data_mirror_task4`

## 关键文件证据
- 映射总表：`/root/DTA/github/mapping/data_mapping/task4_real_chain_20260426/training/sample_feature_paths.csv`
- EVOTopo 就绪索引：`/root/DTA/github/mapping/data_processing/task4_real_chain_20260426_evotopo_map/evotopo_evidti_ready_feature_index.csv`
- EVOTopo 映射摘要：`/root/DTA/github/mapping/data_processing/task4_real_chain_20260426_evotopo_map/mapping_summary.json`
- 拓扑输入输出映射：`/root/DTA/github/mapping/topology_task/task4_real_chain_20260426_summary/topology_task_input_output_map.json`
- 拓扑结果：`/root/DTA/github/result/topology_task/task4_real_chain_20260426_summary/summary_result.json`
- 训练结果：`/root/DTA/github/result/training/task4_real_chain_20260426_train_smoke/metrics.json`
- 训练运行元信息：`/root/DTA/github/result/training/task4_real_chain_20260426_train_smoke/run_meta.json`
- 训练日志：`/root/DTA/github/log/training/task4_real_chain_20260426_train_smoke/runtime.jsonl`

## 校验快照
- `mapping/data_mapping/task4_real_chain_20260426`：源/目标文件数均为 10，字节数一致（150911675）。
- `mapping/data_processing/task4_real_chain_20260426_evotopo_map`：源/目标文件数均为 5，字节数一致（14342156）。
- `result/training/task4_real_chain_20260426_train_smoke`：源/目标文件数均为 8，字节数一致（8617）。

## 备注
- 当前 Task4 映射索引内仍保留了历史绝对路径（如 `/root/autodl-tmp/...`），但索引、拓扑、训练结果与日志产物本体已统一归集到 `/root/DTA/github` 目录树中，满足归档与验收留痕。
