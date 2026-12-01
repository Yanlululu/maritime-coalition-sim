# 多无人艇连续环形观测与动态联盟调度

当前独立研究工程位于 [usv_marine_monitoring_base](usv_marine_monitoring_base/README.md)。采用 APF 反应式动态目标、ARBoids 3-DoF 双推进器闭环及共享 SAC，以及 HeteroMRTA 注意力动态联盟调度。该工程独立于其他 ARBoids/CITF 研究。

- [完整工程与原论文模块映射](usv_marine_monitoring_base/README.md)
- [本次真实训练与留出评测](usv_marine_monitoring_base/RESULTS.md)
- [完整模型、轨迹与日志发布包](https://github.com/Yanlululu/maritime-coalition-sim/releases/tag/apf-ring-base-20261201)
- [ARBoids 完整原始归档](https://github.com/Yanlululu/upstream-arboids-archive)
- [HeteroMRTA 完整原始归档](https://github.com/Yanlululu/upstream-heteromrta-archive)

```bash
git clone --recurse-submodules https://github.com/Yanlululu/maritime-coalition-sim.git
cd maritime-coalition-sim/usv_marine_monitoring_base
bash reproduce.sh smoke
```

原仓 `refs/` 固定原始提交。当前提交之前的预定测线/合作浮标工作保留在 Git 历史及旧目录中，其结果未计入本次 APF 环形观测实验。详见当前工程内的 CFM 因果适配说明和真实实验范围。
