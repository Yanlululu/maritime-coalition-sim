# 海上多无人艇协作研究底座

主入口是 `maritime.py`，海上实现位于 `marine/`。本分支将 ARBoids 的完整基础学习结构和 HeteroMRTA 的注意力条件序列决策，改造到同一套海上物理任务中；不再以两个原作者任务分别能运行代替海上系统。

目标是形成可以独立训练、运行、比较和继续研究的基础系统。开题报告提供研究方向，不是不可调整的软件规格。艇队规模、目标运动、任务时限、有效合围条件、参考方位、海流、控制与调度周期、课程和训练设置均集中配置。每次实验内部保持定义一致，不用更改后的条件解释旧结果。

## 已实现的执行流程

海上三自由度运动 → 基础反馈控制 → 多成员持续合围 → 实际确认和释放 → 条件序列组队、等待或增援 → 后续任务执行。上下层共用真实物理时间；调度网络不能用给定服务时间代替合围，也不能强行结束任务或移动成员。

控制包含独立 Boids、SAC、普通残差和自适应融合路径。学习保留完整网络、双 Q、温度、回放、课程、评估和在途续训。调度直接采用完整注意力网络，逐成员更新决策状态，并在实际海上轨迹上进行多次采样和策略梯度更新。

未加入 Transformer 代价预测、CEM、Set Transformer、改进 ALNS，也没有恢复额外安全投影、长时域预测避让或性能验收区间。基本环形引导、距离分离、物理输入限制和明确的待命行为属于公共执行组成，不冒称为学习收益。

## 运行与状态

完整说明、训练和联合运行命令见 [MARINE_BASELINE.md](MARINE_BASELINE.md)。默认实验设置在 `configs/marine.yaml`，短预算联调设置在 `configs/marine_diagnostic.yaml`。Git 检出需初始化子模块；提供的完整源码 ZIP 已展开两份作者源码。

```bash
git submodule update --init --recursive
python -m pip install -r requirements.txt
python maritime.py evaluate --config configs/marine.yaml --out results/marine/boids --count 14
```

本轮确实运行了海上控制训练、固定下层后的调度训练以及联合物理评估，具体范围和负结果见 [VALIDATION_MARINE.json](VALIDATION_MARINE.json)。当前状态是**完整执行流程已接通，基础策略成熟度尚未确立**：短预算融合尚未优于规则对照，多联盟碰撞仍存在，完整默认训练和多种子验证未完成。不得将诊断配置的训练结束写成默认百万步训练完成。

原生算法代码和作者文件保持不变，原入口说明保存在 [NATIVE_BASELINE.md](NATIVE_BASELINE.md)，仅作来源和实现对照。`main`、旧开发分支和历史结果不覆盖。
