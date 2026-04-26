# TopoGate-RelationNet 任务报告

## 1. 任务目标
- 目标：构建以拓扑单元为主干、演化门控为核心、pose关系图与集合聚合驱动的多模态 DTA 模型。
- 输入：`ki_pki_v1/random/fold1` 的样本及其拓扑、图、pair、token、全局特征。
- 输出：样本级 pKi 回归值，并提供 pose/receptor 权重与交互可解释头。
- 成功标准：训练闭环可复现，`val_pearson` 可追踪并用于早停。

## 2. 代码结构
- 训练入口：`run.py topogate-relationnet-dta`
- 训练实现：`code/training/topogate_relationnet_train.py`
- 模型实现：`code/modeling/topogate_relationnet_dta.py`
- 数据层：`code/data_processing/monogate_dataset.py`

## 3. 数学解释
- 拓扑主干：对 `T_grid` 做分轴混合（通道×尺度×统计维），并注入 `rho/ph/gram/core/pose_scalar` 统计。
- Pair 约束更新：在 pose-pair 相容性图上对拓扑单元 token 做更新（TankBind 思路迁移到拓扑 token）。
- 局部几何补偿：消息强度 = 几何邻接 `exp(-dist)` × 化学相容 `sigmoid(MLP(edge))` × 演化门控 `sigmoid(evo)`。
- 两级集合聚合：先聚合 16 pose，再聚合 3 receptor，保持 permutation-invariant。

## 4. 实验设置
- 分割路径：`/root/DTA/data/splits/ki_pki_v1/random/fold1`
- 样本：train=16, val=8, test=8
- 优化器：AdamW，学习率 OneCycleLR
- 关键命令：
```bash
PYTHONPATH=/root/DTA python /root/DTA/run.py topogate-relationnet-dta --task-name task4_real_chain_20260426_train_smoke --strategy random --fold 1
```

## 5. 结果分析
- 参数量：total=27029171, trainable=27029171
- Train：{"pearson": 0.2948263103552661, "spearman": 0.3029411764705882, "rmse": 8.085131287392285, "mae": 7.8498164135962725, "r2": -16.16784514889456, "ci": 0.6333333333333333}
- Val：{"pearson": -0.4619172341388632, "spearman": -0.6904761904761906, "rmse": 5.774098185338037, "mae": 5.199422606267035, "r2": -4.41724496685789, "ci": 0.2857142857142857}
- Test：{"pearson": 0.3607871270213554, "spearman": 0.3333333333333334, "rmse": 9.846656968569507, "mae": 9.715411813929677, "r2": -36.17721980402149, "ci": 0.6071428571428571}

## 6. 后续计划
- 增强 pair-level 约束损失并校准 pose 解释头。
- 对高稀疏分支执行更强的训练期降维/正则策略。
- 扩展多策略矩阵实验并做失败样本误差归因。
