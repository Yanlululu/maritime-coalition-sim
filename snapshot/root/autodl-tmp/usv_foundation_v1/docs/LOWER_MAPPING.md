# ARBoids 底层算法映射与核验边界

本文件记录原始 ARBoids 与海洋观测底层控制器的对应关系。原始代码位于独立工程同级的 `../refs/ARBoids`；原仓保持不改动。实际固定提交、依赖版本及执行结果由 `source_check.py` 写入指定 JSON 文件，不在本文手填核验数值。

## 逐项映射

| 原始模块 | 海洋观测模块 | 保留内容与任务接口改动 |
|---|---|---|
| `train/envs/modules.py:WAMV` | `marine/dynamics.py:advance_hulls` | 保留平面纵荡、横荡、艏摇，质量/附加质量、科氏项、线性与二次阻尼、两推进器和原积分顺序。以等价对角求解替代原常矩阵正规方程。 |
| `TADgame.py:_Boid_navi_step` | `marine/world.py` 内 Boids 计算 | 保留 Separation、Alignment、Cohesion 三分力。任务引导改为对当前目标位置、环半径和实时周向间隔的反馈；分离覆盖其他联盟与空闲艇。 |
| `networks.py:ActorAdap.f1/f2/t1` | `lower.py:MeanObservationEmbedding` | 自艇、Boids、邻艇三支路，宽度分别为 256、256、128；邻艇逐项嵌入后取均值。观测维度按任务扩展，填充位置用显式掩码排除。 |
| `ActorAdap.l1/l2` | `LowerPolicy.hidden1/hidden2` | 保留 640→512→512 主干和 LeakyReLU。 |
| `ActorAdap.mean_layer/log_std_layer` | `LowerPolicy.mean/log_std` | 两维 Gaussian Decision、重参数化采样、log-std 截断及 tanh 压缩。 |
| `ActorAdap.a1/adap_layer` | `LowerPolicy.action_embedding/adapter` | 同时编码 Decision 与 Boids 两组双推进器动作；结合状态生成 θ∈[0,1]。 |
| `networks.py:CriticSAC` | `lower.py:TwinCritic` | 独立两支 Q，各自编码状态与三维联合动作 (a_DRL,left,a_DRL,right,θ)，保留 768→512→512→1 结构。 |
| `policy/SAC.py:SAC.learn` | `lower.py:SharedSAC.update` | 保留双 Q 最小值、熵正则、重参数化 Actor 更新、自适应温度和软目标更新。增加非有限值报错与梯度裁剪。 |
| `train/train.py` | `marine/lower_train.py` | 共享策略逐艇回放、热身探索、训练期 Adapter 噪声、四阶段机动倍率课程。艇数扩展为 3–6；任务观测、奖励与终止条件重写。 |

## 动力学细节

质量与附加质量之和为 diag(380,400,1430)，双推进器限幅为 [−500,1000] N，归一化动作映射为 clip(750a+250)。每个名义控制周期为 0.20 s，包含四个 0.05 s 积分子步；事件可以在子步边界截短控制周期。

原模型先按旧地固速度推进位姿，再在新艏向投影旧速度计算加速度。原模型把包含艏摇流扰的 r 写回速度状态；本移植保留这一原代码行为，不能解释成重新推导、修正过的连续时间海流模型。核验同时覆盖零和非零艏摇流扰及超限推力输入。

## 神经网络等权重核验

运行：

```bash
.venv/bin/python -B -X utf8 source_check.py --out results/source_check.json
```

脚本完成以下真实执行：

1. 原 WAMV 和移植动力学接受同一推力历史及同一海流，比较六维艇状态。
2. 原始 `TADEnv` 实际 reset，并使用原 `ActorAdap` 的 AdaRes 动作推进原 APF 目标与三艘 WAMV。这里的 Actor 为随机初始化，用途是验证原版最小运行通路，不构成原论文性能复现。
3. 将原 ActorAdap/CriticSAC 的线性层权重逐层拷贝至临时移植网络实例，对 3、4、5、6 艘联盟分别比较确定性动作、同随机数采样动作、tanh 对数密度以及两支 Q。
4. 原邻艇输入只有两个特征，海洋观测输入增加相对速度和艏向等特征。对照时只在诊断实例中把新增输入列的权重置零，原两个特征放入前两列；非有效邻居填充为非零值，验证显式掩码正确排除填充。实际训练网络与 checkpoint 不被修改。
5. 保留 HeteroMRTA 官方权重严格载入、原环境第一次真实分配及注意力移植前向对照。运行结束重新确认两份 refs 的 Git 工作树仍干净。

上述等权重核验确认的是保留网络的计算拓扑及均值池化语义；不声称新任务的观测含义、奖励、初始条件或训练后策略与原任务相同。

## 适配与原样复用的界限

- 原 Boids 推力映射是单位方向力与艏向误差映射。海洋观测控制若启用纵荡/艏摇阻尼伺服，应将其记录为持续环形观测接口适配，不能标注该映射逐式未改。
- 原源码 Adapter 使用每步一个共享均匀扰动标量；海洋实现的噪声粒度和分布以配置与训练日志为准。Gaussian 选项与原代码的 Uniform 选项必须区分。
- 任务机动倍率作用于新的 APF 目标运动，而原任务作用于原目标推进器上限；二者属于课程机制的任务映射，不具有相同物理量含义。
- APF 目标受当前艇位置影响，不同调度方法即使初始种子相同，目标轨迹也通常不同。配对评测共享初态与外生随机过程，不能要求内生目标轨迹相同。
- 数值通路和网络等价核验不能证明学习收敛或安全性。安全完成率、碰撞率与完工时间必须来自独立闭环评测输出。
