# 固定相邻融合检查点：dev只读描述

|训练种子|检查点|安全/碰撞/超时 前→后|丢失/新增安全案例|终局类别不变|
|---|---|---|---|---|
|41|350000→360000|59/8/33 → 58/11/31|6/5|83/100|
|73|360000→370000|73/2/25 → 64/4/32|12/3|81/100|

全部200条配对行见paired_cases.csv；逐规模、难度、交叉格、碰撞时间/类型、hold重置、λ与日志梯度见summary.json。原始验证行与11点progress输入独立保留在inputs，并记录SHA。

- paired units are (fleet size,scene_seed), with repeated target seeds across sizes; not three independent training seeds
- lambda mean is per-episode vessel-time mean; genuine temporal metric is mean over per-member within-episode temporal standard deviations, not pooled fusion_weight_std
- episode durations and visited states differ, so lambda/temporal-std changes are not causal effects
- progress metrics are the most recently logged update every1000 world steps, not means over all updates or a fixed diagnostic batch
- raw lambda time series, per-collision vessel identities/geometry and maximum hold/duration are not in these records; not inferred
