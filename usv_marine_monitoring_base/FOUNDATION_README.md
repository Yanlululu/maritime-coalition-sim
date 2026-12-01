# Foundation 当前入口与报告生成

本文是数据与报告接口的详细说明；一键入口见 `README.md`。当前物理/控制/调度代码位于 `env/`、`control/`、`scheduling/`；历史 `marine/` 和旧 upper 权重不用于当前主线。

v1.1 的 `GenericALNS` 是通用自适应框架：随机、最差及相关任务破坏，贪心及 Regret-2 修复，历史得分更新轮盘赌权重，模拟退火决定搜索链接受。每次事件对未启动任务搜索并启动当前可执行的互斥空闲联盟；实际派出的增援与既有成员不可撤换。它未实现未来三类定制创新算子。解析规划代理按真实 dev 控制轨迹标定，不允许替代物理执行时间。

## 数据与训练入口

从工程根运行；以下命令是可复现入口，不表示已经执行或通过。

```bash
python -X utf8 foundation.py train --out results/v11/main_training --workers 6
python -X utf8 foundation.py full --out results/v11/reproduction --skip-training --training-root results/v11/main_training --workers 16 --calibration-horizon 180
# 以下两条是独立采集入口；完整发布使用同一pipeline登记的参数：
python -X utf8 scripts/collect_ch4_rollout_data.py --out data/ch4-measured --checkpoint results/v11/main_training/fusion_seed_41/stable_best.pt --states 240 --horizon 20
python -X utf8 scripts/collect_ch5_efficacy_data.py --out data/ch5-measured --checkpoint results/v11/main_training/fusion_seed_41/stable_best.pt --states 2592 --sampling-protocol pressure-v2 --seed-start 2600000 --horizon 180
```

使用版本库中已有的 `data/benchmarks_v11/dev` 与 `data/benchmarks_v11/eval`；不要为了复现而重新生成冻结库。训练角色和 seed 必须与 checkpoint 及正式来源登记一致。完整驱动检查所有六个正式模型、实测平台期和物理/控制源码身份，拒绝用诊断权重或端点消融代替。采集器完整参数以 `--help` 为准，worker 数按容器实际配额与内存配置，不能误用宿主机总容量。

正式 Ch5 采用在独立 dev 试验后冻结的 `pressure-v2` 风险富集设计：时限 30/60/120/180 s 的抽样概率为 1/2、1/6、1/6、1/6，规模、机动档位、阶段与增援分配分层平衡。该数据不代表自然任务的失败率，不能用于自然分布规划代理校准；完整管线另用 `natural`、H=180 s 的 dev 轨迹进行标定。自然协议仍是独立采集器的默认值，因此复现正式 Ch5 必须显式提供上述参数。

独立纯 SAC 使用 `control.train --policy-mode sac` 或配置 `policy_mode: sac` 训练，评估参数为 `--checkpoint SAC:41=实际纯SAC权重`（三个 seed 均传）。只有显式 `--sac-endpoint-ablation` 才允许共享 actor 的 λ=1 端点消融，不能计入独立 SAC 主结果。多目标也必须传入全部三个融合 seed，外加包含对应控制器 SHA 的 dev 标定文件。手动缩减测试必须使用 `--allow-partial`；完整发布不接受部分结果。

## 报告入口

```bash
# 完整full入口会传入六个训练目录、全部评价、两数据集、实际检查及场景审计：
python -X utf8 scripts/build_foundation_report.py --help
python -X utf8 scripts/audit_scenario_parameters.py --dev data/benchmarks_v11/dev --eval data/benchmarks_v11/eval --evaluation-manifest results/v11/reproduction/single/evaluation_manifest.json --evaluation-manifest results/v11/reproduction/multi/evaluation_manifest.json --out results/v11/reproduction/scenario_audit.json --require-complete
```

脚本只读取实际记录，不运行训练或评估，不补造终态与检查结果。缺失证据输出 MISSING。`--fail-on-incomplete` 在任何必需门禁没有通过时返回退出码 2；不加此选项可生成阶段诊断报告。`--skip-figures` 会把图件门禁记为 MISSING。PDF 绘图使用 Matplotlib，不需要神经网络推理；schema 检查需要 `jsonschema`，缺失时不会记通过。

输出包括 `FOUNDATION_REPORT.md`、`report.json`、`acceptance_gates.json`、真实日志可用时的 `training_curves.pdf` 与 `representative_trajectories.pdf`，以及 `checksums.json`/`checksums.sha256`。代表轨迹先选择每规模/方法的成功时长中位数，再加入按场景 seed 排序的失败案例；默认至多 48 页。选择清单保存在 report.json。

默认 SHA256 覆盖源码、提供的元数据/日志/训练 checkpoint、生成产物和绘图使用的轨迹。`--hash-all-evidence` 进一步覆盖每个输入 episode 引用的原始 NPZ 和事件日志。校验清单明确标注覆盖范围，不暗示未列文件已校验。

报告还执行独立的只读 `release_evidence_integrity` 审计，逐回合核对物理轨迹与时钟、实际控制器角色和权重身份、融合权重统计、安全筛选调用及增援事件，并核对 Ch5 增援前后的真实成员变化。审计结果写入 `release_evidence_audit.json`，与对应原有门禁做逻辑 AND；它不能把已有 FAIL 或缺失证据改判为 PASS。发布打包必须再次验证该审计和完整 SHA256 覆盖。

## 实际检查记录格式

`--checks` 只接受已执行命令的记录。相对 log 路径相对于该 JSON 文件所在目录解析。以下是字段模板；必须以真实退出码、命令和日志替换，不要把模板用作通过证据。

```json
{
  "schema": "usv-foundation-checks-v1",
  "checks": [
    {"name": "pytest", "command": "实际执行的命令", "exit_code": null, "executed": false, "log": "actual-pytest.log"},
    {"name": "smoke", "command": "实际执行的命令", "exit_code": null, "executed": false, "log": "actual-smoke.log"}
  ]
}
```

实际成功记录需退出码 0、非空命令和存在的日志。pytest 日志还必须有正的 `N passed` 计数。可加 `log_sha256` 锁定日志身份。记录仅体现所附检查的范围，不会自动声称源码网络等价或完整烟测范围。

## 输入契约

| 输入 | 必需文件与主要字段 |
|---|---|
| 评估目录 | evaluation_manifest.json；episodes 下每 episode JSON、同 stem NPZ 和 events.jsonl；原始终态、场景/权重 SHA、trained_seed、confirmation_checks、constraint_violations。 |
| 训练目录 | config.json、provenance.json、train.jsonl、validation.jsonl、summary.json、selection.json、完整lower.pt与推理stable_best.pt；真实SAC和模仿更新分开；角色、seed、源码身份、最终课程及平台期。 |
| 冻结集 | dev/eval分别六组各100个不同scene SHA256；分区不重叠，单目标跨规模配对种子有意相同；generator版本、字节身份、冻结和首次评价时间有记录。 |
| Ch4 | dataset.jsonl、collection_summary.json、引用 snapshot；usv-ch4-rollout-v1，真实 J 与状态恢复身份。 |
| Ch5 | dataset.jsonl、collection_summary.json、引用 snapshot；usv-ch5-efficacy-v1，真实未来确认/剩余时间或删失结果。 |

性能门禁逐训练 seed 判定，均值±标准差和 pooled 比例同时报告。成功时长仅统计 safe_success，不把失败停止时长当作成功 Makespan。Boids跨seed复跑不代表三个独立训练。只有dev允许调参；若根据eval失败返工，必须披露该集合已变成回归数据，并使用新的未触碰确认集支持独立测试结论。

## 七项反退化门禁

`data/foundation_gates.py` 从实际记录计算，`acceptance_gates.json` 保存输入证据与失败原因：

| 门禁 | 核心证据 |
|---|---|
| no_dead_scenario_parameters | 物理读取注册、真实轨迹敏感性、dev/eval隔离与时间身份。 |
| nontrivial_difficulty_and_capability_gradient | Boids 3/1完成55%–85%；高机动5/6艇较3艇提高至少5个百分点或安全成功时间改善10%。 |
| fusion_weight_non_collapse | 每seed episode平均lambda在[.15,.85]、状态变化、统一安全筛选开启且有实际干预。 |
| baseline_statistical_separation | 各规模四方法无两两完全重合；融合成功率提高至少3个百分点，或配对场景成功时间差95%区间支持安全提速。 |
| control_safety_and_performance | 每seed按规模检查成功及碰撞阈值；真实早期→后期改善、独立五点平台期。 |
| multi_target_3seed_and_reinforcement_activity | 完整2400回合、实际增援、ALNS算子历史、零约束违规、碰撞限制与9/4成功要求。 |
| data_volume_and_informativeness | Ch4≥10000及同态配置代价变化；Ch5≥2000、≥20%真实中途增援及10%–45%失败/删失，实际失败与窗口删失分别统计。 |

这些门禁不替代pytest、smoke、严格持续保持、互斥终态、全量文件校验等工程要求。附加诊断标为非强制时，不得用它替代任何用户必需门禁。发布打包会再次读取实际完成收据与全部强制状态；不会因存在报告文件就宣称完成。
