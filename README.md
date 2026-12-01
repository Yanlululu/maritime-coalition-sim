# 多无人艇连续协同环形观测研究底座

当前分支建设 **v1.1-foundation**：事件驱动联盟调度、标准 Fossen 3-DoF 双推进器闭环、可配置 Boids/SAC 融合、连续保持确认和统一安全筛选。v1.1 增加独立 dev/eval 难度库、随机 Adapter 与双温度 SAC、多算子自适应通用 ALNS、实测效能标定和反退化验收。旧 HeteroMRTA 强化学习上层保持归档，不再作为主线训练。发布状态以对应版本的实测报告与验收 JSON 为准。

- [完整工程、模块映射与复现命令](usv_marine_monitoring_base/README.md)
- [Foundation 实测报告与验收状态](usv_marine_monitoring_base/FOUNDATION_REPORT.md)
- [v1.0-foundation 权重、日志和数据](https://github.com/Yanlululu/maritime-coalition-sim/releases/tag/v1.0-foundation)
- [ARBoids 原始源码归档](https://github.com/Yanlululu/upstream-arboids-archive)
- [HeteroMRTA 原始源码归档](https://github.com/Yanlululu/upstream-heteromrta-archive)
- [历史 c3e4d25 实验发布包](https://github.com/Yanlululu/maritime-coalition-sim/releases/tag/apf-ring-base-20261201)

```bash
git clone --recurse-submodules https://github.com/Yanlululu/maritime-coalition-sim.git
cd maritime-coalition-sim/usv_marine_monitoring_base
python -m pip install -r requirements.txt
python -X utf8 foundation.py smoke --out results/smoke-foundation
# 全量训练、独立开发/评测场景、多种子基线、数据与报告：
python -X utf8 foundation.py full --out results/v11/reproduction --workers 16 --training-workers 6 --calibration-horizon 180
```

原仓 `refs/` 固定原始提交且不修改。主代码位于 `usv_marine_monitoring_base/`；历史原型保留在 Git 历史和归档目录，旧结果不充当 Foundation 数据。本阶段仅建设研究底座，不实现后续 Transformer/CEM 或 Set Transformer/创新 ALNS 模型。
