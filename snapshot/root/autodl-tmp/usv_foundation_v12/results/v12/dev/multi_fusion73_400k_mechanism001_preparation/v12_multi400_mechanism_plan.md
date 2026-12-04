# 固定 fusion73@400k 的 32 回合多目标机制复核准备

状态：PREPARED_NOT_RUN。未启动仿真、训练或评测，未读 eval，未校准或修改代理/场景/算法接口。等待根代理确认当前资源及正在运行的 AR actor-LR 对照已经完成。

目的：复核跨联盟碰撞、真实等待/期限压力、有效成员与角向覆盖/持续保持的剩余失效机制；不进行方法排名、收敛认定或正式门禁评分。

## 固定控制器与已有证据

- 原终点 full parent：`/root/autodl-tmp/usv_foundation_v12/results/v12/main_training_attempt002/fusion_seed_73/lower.pt`，SHA-256 `539907c9186ae826260dd41e8df00ef9a0c285f0800ab7100fd543e96f77eebe`，143,051,807 bytes。已流式核对所给 SHA，没有反序列化 full checkpoint/replay。
- 唯一执行权重：`/root/autodl-tmp/usv_foundation_v12/results/v12/main_training_attempt002/fusion_seed_73/checkpoints/validation_000400000.pt`，SHA-256 `c27da63f61fbbd7687f684acba42e52d0a1a5265ed79290e341f890580828d90`，2,442,439 bytes。实际通过现有 `read_checkpoint` 读取元数据：标准 `marine-foundation-sac-v3`、`inference_only`、400000 步/198001 RL 更新、width512、main/fusion/seed73、replay=None。不是 `best.pt`，不是 actor-LR 私有诊断格式。
- 原始推理快照与终点 full 的出处、计划终点和训练计数一致；未额外宣称本次做过两个完整对象的 tensor 逐位比较。
- 清查时间：2026-12-02T20:51:29.394557+00:00。仅扫描 `results/v12/dev` 的评测 manifests，未发现使用上述原终点 full/inference 权重的同方案结果。未来启动时若输出目录已存在，脚本拒绝覆盖或盲目重跑，先复用/审阅已有证据。
- 可复用旧证据：`results/v12/dev/multi_interface_attempt002` 的原 30k/seed41 32 回合（2 安全、14 超时、9 队内碰撞、1 跨联盟碰撞、6 艇–目标碰撞）；`execution_trace001` 是当前统一 IDLE 执行层的 1 回合实际 CLI/证据链审计。
- 旧 30k 与新 400k 属于不同训练 seed/attempt，GenericALNS 也由 seed41 变为 seed73；旧 32 回合缺少当前 IDLE execution_policy 标识。新旧只能比较可观察失效机制，不构成“仅训练步数变化”的配对因果消融。比较时仍按 scene SHA 对齐，明确 implementation fingerprint 差异。

## 固定场景与执行命令

dev manifest SHA-256：`d371e270e3c482cf8d5e5678cf82b2f317c175832058d9da2bda298233fccd55`。每组按 manifest 顺序前 4 场景，8 个初态 × 4 调度方法 = 32 回合。不挑选结果、不换失败案例。

| 组 | 冻结场景 ID | SHA-256 |
|---|---|---|
| 6_3 | dev-6_3-29140000 | `de6ec93cc3467be3bd75f19ebe2d5a2e1b65e1f6908cef99ca606331aa41a398` |
| 6_3 | dev-6_3-29140001 | `721f9c2015485a0c345247c90cfc1026162056808caf4e22c3c5f94b664df688` |
| 6_3 | dev-6_3-29140002 | `b0511d705762570f668421f872740ccedbb3f41a58c2a0ddd3b7ce060d71c9bd` |
| 6_3 | dev-6_3-29140003 | `b922bbd963ffa5f9e2e08285d027460723ffbf4c1ca6d1385ddf44b906c351d3` |
| 9_4 | dev-9_4-29150000 | `07fec3c7254320e16f7aea27524527ace81dba7e4b43eae58e9b6a044963c6e6` |
| 9_4 | dev-9_4-29150001 | `ccf991cc4326adcbc07f7165a0076c101d1868cca2507032c76354359a38d3c4` |
| 9_4 | dev-9_4-29150002 | `8d49a21d2e05e1387ee6ccd0f81e8e00fa6ae4db948df4bafaf4dbf9f70b3e6e` |
| 9_4 | dev-9_4-29150003 | `12beaadba6bb42ddfb66d728fcfdd32567162285d691045d335d1e7eeba4ce1f` |

具体 CLI（仅供根代理在资源检查后执行）：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
/root/autodl-tmp/usv_marine_monitoring/usv_marine_monitoring_base/.venv/bin/python -u \
/root/autodl-tmp/usv_foundation_v12/scripts/evaluate_foundation.py multi \
  --dataset /root/autodl-tmp/usv_foundation_v12/data/benchmarks_v12/dev \
  --out /root/autodl-tmp/usv_foundation_v12/results/v12/dev/multi_fusion73_400k_mechanism001 \
  --checkpoint ARBoids:73=/root/autodl-tmp/usv_foundation_v12/results/v12/main_training_attempt002/fusion_seed_73/checkpoints/validation_000400000.pt \
  --trained-seeds 73 --groups 6_3 9_4 \
  --methods NearestDistance Fixed3Parallel NoReinforcement GenericALNS \
  --controller-baseline ARBoids --workers 1 --device cpu \
  --limit 4 --alns-iterations 16 --allow-partial
```

已准备 `work/v12_multi400_mechanism_launch.py`，默认只打印命令，只有显式 `--execute` 才执行上述 CLI。该脚本固定权重/parent/dev SHA、拒绝已有输出目录，并保存 diagnostic_protocol.json 与 cli_exit.json；不启动训练、不加载 full/replay、不改变时间或任务判据。根代理可将该单文件传入服务器后审阅执行；本次没有上传或执行它。

## 证据复用与机制读出

- evaluator 自动保留每控制步真实 state、target pose/velocity、assignments/status、valid_counts、max gap、hold、raw/applied action、thrust、policy_action、idle_override、fusion weights、任务确认与调度事件。
- 启动脚本在真实 CLI 返回后复用 `scripts.audit_release_evidence` 的 `EvidenceReader`、`audit_trajectory`、`audit_events`、`audit_idle_execution`、`audit_fusion` 与 `validate_execution_policy`，生成 `execution_chain_audit.json`。这是部分诊断证据核对，不调用要求完整训练/Ch5 注册表的全发布审计，也不虚称发布门禁 PASS。
- 碰撞：保留互斥真实终局；由碰撞末帧与前序轨迹记录两者身份、所属联盟、IDLE/APPROACHING/ENGAGED 状态、相对速度和安全筛选实际动作改变。区分跨联盟交会、队内相互作用与艇–目标碰撞，不以最近端点单独声称因果。
- 等待/时限：依据真实 wait_for_crew_started/finished、task_started/reinforced、物理 assignments 和逐任务 deadline，报告等待段、尚忙成员、未启动目标、启动剩余时限及真实完成释放时刻；不拿代理估计耗时充当物理时钟。
- 几何/保持：逐目标报告 max valid count、valid>=3 且 gap<=160° 的帧数、valid>=3 但缺口不达标的帧数、最大连续 hold、实际中断/归零；区分未到位、同侧聚集与已覆盖后的保持中断。复用原 `work/v12_multi_attempt002_diagnosis.py` 的字段口径，不新增闭环回合取代失败。
- 新旧对照以每个 (scene SHA, method) 的真实事件/轨迹为单位。最多可报告 4 场景/方法的描述性计数，不作显著性或算法优劣结论；终点未达平台是明确限制。
- 效能估计器始终使用现有未校准解析占位实现，CLI 不提供 --efficacy-calibration。其预测误差可能影响等待、增援与联盟规模选择，因此多目标失败不能全部归因于底层控制。

## 资源、输出与停止边界

- CPU：1 个 worker、各数值库 1 线程、device=cpu，无 GPU；仅根代理在 AR actor-LR 对照完成并测量当下共享预算后启动。初步预留 1–1.5 GiB RAM，不把该估算当实测峰值。
- 旧 32 回合占用 17.45 MiB，episode wall_seconds 合计 135.8s、18222 控制调用。当前 8 个冻结 horizon/dt_control 对 32 回合的调用数上界为 33576；简单按调用量外推约 32.2 MiB、4.2 分钟串行计算。该估算受新 IDLE/调度开销、终局长度、压缩率和 CPU 竞争影响；计划给 100 MiB 存储余量与约 5–15 分钟窗口，不承诺耗时。
- 只读清查时工作卷剩余 8.38 GiB；这是 2026-12-02T20:51:29.394557+00:00 的快照，启动前须由根代理复核。权重直接从原推理文件只读挂载，不复制 143 MB full parent。
- 唯一新输出目录：`/root/autodl-tmp/usv_foundation_v12/results/v12/dev/multi_fusion73_400k_mechanism001`。包含原始 episodes/*.json、轨迹 NPZ、事件 JSONL、evaluation_manifest.json、partial summary/CSV、diagnostic_protocol.json、CLI 日志/退出收据与 execution_chain_audit.json。
- 完成 32 回合后停止，不为更好结果自动改参数、换场景、重训、校准或额外重跑。若错误/证据不一致，保留实际输出并交由根代理诊断；不把诊断直接纳入正式 eval 或收敛权重注册。
