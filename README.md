# 多无人艇连续协同环形观测研究底座

当前工作区执行 **v1.2-foundation 整改，尚未验收发布**。主线为事件驱动动态联盟、Fossen 三自由度闭环、Boids/SAC 可配置融合及持续保持确认。v1.2 使用短视距反应式安全投影、无 Boids 特征且零 BC 的纯 SAC、自然截止时限和冻结 train/dev/eval；历史版本结果不充当新版本证据。

- [工程说明与复现命令](usv_marine_monitoring_base/README.md)
- [当前研究进展与实测记录](usv_marine_monitoring_base/RESEARCH_PLAN.md)
- [v1.2 冻结验收定义](usv_marine_monitoring_base/docs/V1_2_ACCEPTANCE.md)
- [v1.1 历史发布](https://github.com/Yanlululu/maritime-coalition-sim/releases/tag/v1.1-foundation)
- [ARBoids 原始归档](https://github.com/Yanlululu/upstream-arboids-archive)
- [HeteroMRTA 原始归档](https://github.com/Yanlululu/upstream-heteromrta-archive)

```bash
git clone --recurse-submodules https://github.com/Yanlululu/maritime-coalition-sim.git
cd maritime-coalition-sim/usv_marine_monitoring_base
python -m pip install -r requirements.txt
python -X utf8 baselines/attention_upstream/fetch_sadcher.py --source-root /path/to/cache/SADCHER
python -X utf8 foundation.py check --out results/v12/checks --sadcher-source-root /path/to/cache/SADCHER
python -X utf8 foundation.py full --out results/v12/reproduction --workers 8 --training-workers 2 --sadcher-source-root /path/to/cache/SADCHER
```

refs/ 固定原始提交并保持不变。本阶段不实现后续 Transformer/CEM 或 Set Transformer/创新 ALNS 模型。最终发布只接受新版本完整实测报告、七组门禁全 PASS 和 SHA-256 证据链。
