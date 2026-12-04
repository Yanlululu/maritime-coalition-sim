# v1.0-foundation 实验资产

[GitHub 发布页](https://github.com/Yanlululu/maritime-coalition-sim/releases/tag/v1.0-foundation) 保存完整权重、回放缓冲区、训练日志、逐回合评测与样本数据。Git 中保留源码、600 个冻结场景和可审阅报告。

所有 tar.gz 从仓库根目录解压；内部路径以 usv_marine_monitoring_base/ 开头。不要在该子目录内解压。压缩包的 SHA256 与字节数见发布附件 ARTIFACTS.json 和 SHA256SUMS。

| 资产 | 内容 |
|---|---|
| foundation-fusion-training.tar.gz | 三个融合种子的完整训练目录、所选/最终/中间 checkpoint 与 replay。 |
| foundation-sac-seed41/73/109-training.tar.gz | 各独立纯 SAC 训练目录；每个种子一个附件。 |
| foundation-evaluations-data.tar.gz | 4,800 单目标 + 800 多目标回合、所有轨迹/事件及 Ch4/Ch5 数据。 |
| foundation-development-attempts.tar.gz | 失败及保守诊断训练；完整保留而不作为最终模型。 |
| foundation-report-archive.tar.gz | 报告、PDF/PNG、本地/服务器检查及只读旧 RL 调度器/upper.pt。 |
| foundation-source.tar.gz | 与交付对应的独立项目源码、冻结场景与接口文档。 |

## 冻结的主权重

每个模型的完整 SHA256 见 MODEL_MANIFEST.json；以下均为真实开发集选择结果。

| 角色/seed | 路径 | 所选物理步 | 所选 SAC 更新 | 整次训练步/更新 |
|---|---|---:|---:|---:|
| fusion/41 | results/foundation/training/fusion_seed_41/stable_best.pt | 15000 | 6989 | 35000/16989 |
| fusion/73 | results/foundation/training/fusion_seed_73/stable_best.pt | 25000 | 11989 | 35000/16989 |
| fusion/109 | results/foundation/training/fusion_seed_109/stable_best.pt | 15000 | 6989 | 35000/16989 |
| sac/41 | results/foundation/training_sac/sac_seed_41/stable_best.pt | 70000 | 34489 | 80000/39489 |
| sac/73 | results/foundation/training_sac/sac_seed_73/stable_best.pt | 45000 | 21989 | 45000/21989 |
| sac/109 | results/foundation/training_sac/sac_seed_109/stable_best.pt | 35000 | 16989 | 50000/24489 |

所选 checkpoint 可能早于训练终点。lower.pt 含最后训练状态及 replay，stable_best.pt 是评测模型。模仿初始化在 manifest 中单独计数；不计为 SAC 更新。

Ch4 样本位于 results/foundation/ch4/dataset.jsonl，Ch5 位于 results/foundation/ch5/dataset.jsonl。Schema 与单位说明见 data/README.md。

部分方法/种子分批评测目录标记 partial=true；最终报告按场景哈希与角色/种子合并并验证完整网格，不将任何单批冒称全量。

最终主线固定了安全控制与标准接口；融合学习权重接近零、GenericALNS 的经验代理未校准，均已在报告披露。未来创新实验需要另行冻结未使用的测试集。
