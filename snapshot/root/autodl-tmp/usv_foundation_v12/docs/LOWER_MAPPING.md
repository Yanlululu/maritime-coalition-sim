# ARBoids 底层算法映射与核验边界（v1.1）

当前执行路径为 `env/` 与 `control/`。原始 ARBoids 归档固定在提交 `67bfd8577c94b1e3a52deca4e77006eba1739c82`，外层仓库通过 `refs/ARBoids` 子模块引用只读备份。本底座保留完整网络主干与三自由度推进器控制，并明确区分原算法结构、任务适配和 v1.1 训练分布修复。

## 原始模块与当前实现

| 原始 ARBoids 模块 | 当前类或函数 | 保留内容与明确改动 |
|---|---|---|
| `train/envs/modules.py:WAMV` | `env/dynamics.py:derivative`、`advance_hulls`、`to_thrust` | 沿用质量、阻尼及双推进器参数，使用修正后的 Fossen 平面三自由度方程和显式输入饱和。当前积分与海流语义见下文，不宣称与原 WAMV 逐位等价。 |
| `train/envs/TADgame.py:_Boid_navi_step` | `control/guidance.py:fields`、`velocity_to_thrust` | 分别计算 Separation、Alignment、Cohesion；增加目标速度前馈、参考环方位的径向/切向反馈及动力学伺服。这是环形观测任务适配，不是原单位方向力映射的逐式复制。 |
| `train/policy/networks.py:ActorAdap.f1/f2/t1` | `control/sac.py:MeanObservationEmbedding` | 自艇、Boids、邻艇三支路输出 256、256、128 维；保留逐邻艇嵌入后的均值聚合，增加显式有效位掩码。 |
| `ActorAdap.l1/l2` | `control/sac.py:LowerPolicy.hidden1/hidden2` | 保留 640→512→512 主干及 LeakyReLU。 |
| `ActorAdap.mean_layer/log_std_layer` | `LowerPolicy.mean/log_std`、`sample_components` | 保留两维 Gaussian Decision、重参数化采样、log-std 截断与 tanh 变换。 |
| `ActorAdap.a1/adap_layer` | `LowerPolicy.action_embedding/adapter` | 保留对 Decision 与 Boids 四个动作分量的联合嵌入，以及结合状态的 Adapter 均值头；v1.1 增加一个可学习的标量 `adapter_log_std`，形成条件随机权重分布。 |
| `networks.py:CriticSAC` 两支 Q | `control/sac.py:ActionValue`、`TwinCritic` | 两支独立状态编码器与联合动作编码器；输入仍为 `(a_DRL_left, a_DRL_right, theta)`，保留 768→512→512→1 主干。 |
| `train/policy/SAC.py:SAC.learn` | `control/sac.py:SharedSAC.update` | 保留真实回放、双 Q 最小值、重参数化策略更新与软目标更新；v1.1 修复联合策略密度，并分别学习 Decision 与 Adapter 温度。 |
| 原训练循环与机动课程 | `control/train.py:train`、`_factory`；`control/collectors.py` | 共享策略逐艇回放，3–6 艇及多目标接续的真实物理交互；四阶段 `L_agi` 课程与独立 dev 验证。可选 Boids 模仿预热与 SAC 更新分别记账。 |
| 原任务观测、奖励和终止 | `control/features.py:observe`；`env/world.py:World`；`env/geometry.py:advance_hold` | 观测适配目标、邻艇、Boids 与环覆盖；奖励和终止对齐有效距离环、最大周向缺口、连续保持及全局碰撞。保持中断立即归零。 |
| 新的配置、预测和安全接口 | `control/controller.py:FusionController`；`control/rollout.py:RolloutCost`；`env/safety.py:SafetyFilter` | 动态方位/融合配置、可恢复短时闭环 Rollout，以及覆盖全部艇和目标的有界推力预测筛选；不是原论文既有模块。 |

当前每艇打包观测为 69 维：27 维自艇/任务/Boids 特征、2 维 Boids 动作、最多 5 个七维邻艇特征及 5 个有效位。邻艇槽位不足时由掩码排除，不将填充项计入均值。

## Fossen 内核的物理含义

`env/dynamics.py` 实现 `M ν_dot + C(ν)ν + D(ν)ν = Bτ`。`M=diag(380,400,1430)`，线性阻尼为 `[100,100,980]`，二次阻尼为 `[150,150,950]`，推进器半间距为 1.25 m；每侧推力限于 `[−500,1000]` N，归一化动作映射为 `clip(750a+250)`。横荡保留为受耦合动力学影响的无直接驱动自由度，不以位置或速度裁剪代替动力学。

状态中的 `(u,v,r)` 是艇体坐标下的速度。常量、无旋的地固海流作用于平移运动学；当前实现使用反对称科氏结构，修正了历史 WAMV 代码的速度旋转顺序和艏摇扰动写回语义。因此，保留参数来源不等于保留原积分通路，当前内核不具备与原 WAMV 相同推力历史下的逐位等价声明。

默认物理积分步长为 0.05 s，控制动作周期为 0.20 s，配置周期为 1 s；任务事件可在物理子步边界截短动作周期。`SafetyFilter` 的预测步长和前瞻时域另行配置，其候选始终通过同一 Fossen 方程和真实目标模型推进，实际任务时钟只由 `World.step` 累计。该筛选器提供经验安全防护，不是形式安全证明。

## v1.1 Adapter 分布修复

原源码在前向网络中使用确定性 Adapter，行为采样时另加每步共享的均匀扰动并截断；foundation v1 兼容路径还提供 Gaussian 加性噪声选项。其策略对数密度只包含 Decision 两维；foundation v1 融合训练却采用三维熵目标。行为、Bellman 目标和 Adapter 熵梯度因而不一致。

v1.1 保留 action-conditioned Adapter 均值头，将学习权重建模为条件 Gaussian 的有界变换：

```text
a_DRL = tanh(z_D),                 z_D ~ Normal(mu_D(s), sigma_D(s))
theta = (tanh(z_A) + 1) / 2,      z_A ~ Normal(mu_A(s, a_DRL, a_Boids), sigma_A)
a = (1 - theta) * a_Boids + theta * a_DRL
```

`sigma_A` 由一个可学习标量 `adapter_log_std` 给出。每艇独立重参数化采样；行为、Actor 更新和 Bellman 目标使用相同的条件分布。Adapter 对数密度为 `log Normal(z_A) - log[0.5 * (1 - tanh(z_A)^2)]`，联合密度为 Decision 密度与条件 Adapter 密度之和。代码采用稳定的 tanh Jacobian 表达式，保留 `[0,1]` 变换的 `0.5` 因子。

Decision 与 Adapter 使用独立、可学习的温度，默认目标熵分别为 `−2.0` 和 `−0.5`。纯 SAC 分支只保留两维 Decision 熵，并在行为、回放及 Q 更新中令 `theta=1`。v1.1 不将权重固定为常量，也不把输出限制在验收区间 `[0.15,0.85]`；该区间只能通过真实评测检查。确定性评测使用潜变量均值经过各自的有界变换。

这是对原结构的分布与训练一致性修复，不能标注为原论文完整算法的数值等价复现。`theta_noise` 配置键仅为 legacy 加性噪声兼容保留；v1.1 的随机性由上述条件 Gaussian 给出。

## Checkpoint 与审计边界

当前格式为 `marine-foundation-sac-v2`，分布标识为 `conditional-squashed-gaussian-v2`。`load_actor` 根据格式构造网络；`marine-foundation-sac-v1` 仍走 `legacy-deterministic-v1` 路径，供历史策略对照。它不代表任意原仓权重都可直接载入。

`lower.pt` 是完整训练状态，包含网络、双温度及优化器、随机数状态，以及配置允许时的 replay。验证 checkpoint、`best.pt` 和 `stable_best.pt` 为推理用途，不能替代完整状态续训。`SharedSAC.restore` 拒绝把 v1 确定性 Adapter 静默续训为 v2，也拒绝融合/纯 SAC 模式或熵目标不一致的恢复。

`source_check.py` 仍引用历史 `marine.*` 实现，用于复查当时的原版最小运行通路、历史动力学和等权重网络审计。其旧结果不适用于当前 `env/dynamics.py`，也不证明 v2 的条件采样、联合密度或双温度目标与原源码相同。当前接口、梯度、Jacobian、快照和预测等价性由 `tests/test_control_contract.py`、`test_v11_fusion.py`、`test_environment.py`、`test_v11_predictive_safety.py`、`test_v11_batched_targets.py` 等测试覆盖。

目标 APF 依赖当前艇位置，配对场景共享初态而不保证不同控制器产生相同目标轨迹。单世界/批量目标推进的逐位对照只检验当前实现的数值一致性；学习效果、安全完成率和收敛平台仍以保存的闭环实验日志与报告为准。
