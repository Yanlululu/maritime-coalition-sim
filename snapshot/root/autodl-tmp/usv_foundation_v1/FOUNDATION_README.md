# Foundation 当前入口与报告生成

本文是数据与报告接口的详细说明；一键入口见 `README.md`。当前物理/控制/调度代码位于 `env/`、`control/`、`scheduling/`；历史 `marine/` 和旧 upper 权重不用于当前主线。

`GenericALNS` 当前是单一随机移除/贪心修复算子对的通用 LNS 骨架，没有学习或自适应算子权重。每次事件对全部未启动任务搜索，并把优化计划中当前可执行的互斥空闲联盟实际启动，保留其余完整未来计划；已经活动的任务及本次增援不可撤换。其名称不代表实现了后续创新 ALNS 方法。

## 数据与训练入口

从工程根运行；以下命令是可复现入口，不表示已经执行或通过。

```bash
python -X utf8 -m env.scenarios freeze --root data/benchmarks
python -X utf8 -m control.train --config path/to/actual-training-config.json --out results/train-seed1
python -X utf8 evaluate_foundation.py single --dataset data/benchmarks --out results/single --checkpoint SEED1=results/train-seed1/best.pt --checkpoint SEED2=results/train-seed2/best.pt --checkpoint SEED3=results/train-seed3/best.pt --workers 2
python -X utf8 evaluate_foundation.py multi --dataset data/benchmarks --out results/multi --checkpoint SEED1=results/train-seed1/best.pt --controller-baseline ARBoids --workers 2
python -X utf8 scripts/collect_ch4_rollout_data.py --out data/ch4-measured --checkpoint results/train-seed1/best.pt
python -X utf8 scripts/collect_ch5_efficacy_data.py --out data/ch5-measured --checkpoint results/train-seed1/best.pt
```

`SEED1/2/3` 必须替换成实际整数，与 checkpoint 保存的训练 seed 一致。采集器的完整参数以当前 `--help` 为准。线程/worker 数必须按实测内存和远端配额配置。

独立纯 SAC 使用 `control.train --policy-mode sac` 或配置 `policy_mode: sac` 训练，并在评估时另外传入 `--checkpoint SAC:SEED1=实际纯SAC权重`（每个 seed 都传）。默认拒绝用融合 actor 替代独立 SAC。只有显式传入 `--sac-endpoint-ablation` 才允许共享 actor 的 λ=1 端点消融；报告读取 `controller_role` 和 `method_checkpoints` 区分两种证据。上面的 single 命令还需补齐三个 SAC 专用 checkpoint，才能运行默认四方法全表。

## 报告入口

```bash
python -X utf8 scripts/build_foundation_report.py --evaluation results/single --evaluation results/multi --training results/train-seed1 --training results/train-seed2 --training results/train-seed3 --dataset data/benchmarks --ch4 data/ch4-measured --ch5 data/ch5-measured --checks results/actual_checks.json --out results/foundation-report --hash-all-evidence --fail-on-incomplete
```

脚本只读取实际记录，不运行训练或评估，不补造终态与检查结果。缺失证据输出 MISSING。`--fail-on-incomplete` 在任何必需门禁没有通过时返回退出码 2；不加此选项可生成阶段诊断报告。`--skip-figures` 会把图件门禁记为 MISSING。PDF 绘图使用 Matplotlib，不需要神经网络推理；schema 检查需要 `jsonschema`，缺失时不会记通过。

输出包括 `FOUNDATION_REPORT.md`、`report.json`、`acceptance_gates.json`、真实日志可用时的 `training_curves.pdf` 与 `representative_trajectories.pdf`，以及 `checksums.json`/`checksums.sha256`。代表轨迹先选择每规模/方法的成功时长中位数，再加入按场景 seed 排序的失败案例；默认至多 48 页。选择清单保存在 report.json。

默认 SHA256 覆盖源码、提供的元数据/日志/训练 checkpoint、生成产物和绘图使用的轨迹。`--hash-all-evidence` 进一步覆盖每个输入 episode 引用的原始 NPZ 和事件日志。校验清单明确标注覆盖范围，不暗示未列文件已校验。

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
| 训练目录 | config.json、train.jsonl、validation.jsonl、summary.json；真实 SAC_updates、模仿 updates 分开；最终课程 final_curriculum、mean_return、成功时间和逐 episode 验证记录。 |
| 冻结集 | manifest.json 中六组各 100 个不同 scene SHA256。所有比较使用同组相同初态集合。 |
| Ch4 | dataset.jsonl、collection_summary.json、引用 snapshot；usv-ch4-rollout-v1，真实 J 与状态恢复身份。 |
| Ch5 | dataset.jsonl、collection_summary.json、引用 snapshot；usv-ch5-efficacy-v1，真实未来确认/剩余时间或删失结果。 |

性能门禁逐训练 seed 判定，均值±标准差和 pooled 比例同时报告。成功时长仅统计 safe_success，不把失败停止时长当作成功 Makespan。SAC 依据实际日志标记独立训练或 shared actor 端点消融，Boids 复跑不代表独立训练；冻结集使用过工程调参后需要未来 fresh holdout 才能作最终创新结论。
