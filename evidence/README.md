# 开发评测索引

这些表来自已保全的开发运行。正式评测仍未执行。相同场景在多个种子、策略与训练步数下重复出现，行数不可作为独立场景数量。

| 文件 | 口径 |
| --- | --- |
| [主训练验证](v1.2/v12_development_episodes.csv.gz) | 单目标 53,600 行，多目标 736 行。对应 100 个单目标场景、8 个多目标场景 |
| [分组汇总](v1.2/v12_development_groups.csv) | 按训练批次、任务类型、方法、种子、步数、策略与规模分组，共 2,328 组 |
| [独立记录索引](v1.2/v12_indexed_episode_outcomes.csv.gz) | 4,762 个原始回合文件的路径、哈希和终局。包含主训练验证的 736 个多目标回合，合并时须去重 |
| [来源与口径](v1.2/verification.json) | 12 份单目标验证日志的 SHA-256、共同步数和覆盖范围 |

在仓库根目录运行 `python3 evidence/verify_packaged_data.py`，可核对组内终局、总数及重复索引的一致性。原始 `source_file` 路径相对于[恢复目录](../recovery/README.md)下的 `server/usv_foundation_v12/results/v12/`。
