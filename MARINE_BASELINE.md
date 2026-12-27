# 海上多艇协作基础系统

## 目标与边界

本实现把两份开源算法用于同一套海上协作任务，不要求先把两篇原论文全部复现，也不将开题中的全部设想固化成软件要求。先提供可独立训练、执行、评估和恢复的基础系统；新增研究方法必须在相同物理环境与信息条件下比较。

`marine/` 是自己的海上任务实现；原来的 `core/`、`mrta/` 和两个 `refs` 保留为算法参考与数值对照。没有复制回此前的 Transformer 代价模型、CEM、Set Transformer、定制 ALNS、预测避让、速度增强、安全投影或结果门槛。没有用注意力网络输出一个矩阵再代替原来的条件序列决策。

## 真正复用与真正改造

控制沿用 ARBoids 的自身/上下文/成员分支编码、两层完整 Decision、动作条件确定性 Adapter、双 Q、温度更新、经验回放与软目标更新。直接使用作者层结构并扩展物理实体输入和有效掩码，默认宽度 512，不以微型网络代替。海上观测包含相对位置与速度、方位任务、艇体速度、当前保持进度、剩余时限及其他艇和目标的当前状态。纯 SAC 不读取 Boids 输出。确定性 Adapter 只有两个随机推进器动作，所以本海上实验明确采用目标熵 -2；原生参考的 -3 不被改写。普通残差方法的推力修正和凸融合不是同一种动作定义。

调度直接复用 HeteroMRTA 的完整 AttentionNet（默认128维），保留条件序列决策及同场景多轨迹回报基线。新输入是海上成员与目标状态，不再有外生服务时长。每个成员选择后更新暂定分配，再生成下一成员的观测和掩码；掩码保证本轮结束时新联盟完整。整轮决策在同一物理时刻提交，未满最小规模的暂定联盟不出航。在执成员不可被这个基础调度器撤换，空闲成员可等待、新建联盟或增援。等待会推进真实物理时间，不会停在时间零处反复循环。

调度训练不是原生 HeteroMRTA 的逐字复制：采用完整海上物理回合回报、组内 REINFORCE、按完整轨迹归一损失，不虚构耗时，也不冒称复现原作者异构任务成绩。下层控制在一次调度训练中固定，检查点明确绑定下层版本。原生权重与海上权重不能混载。

## 海上执行

模型保留来源明确的 WAM-V 惯性、阻尼和推力参数，采用体坐标水相对速度、地固恒定海流与三自由度 Fossen 型运动方程；使用 RK4。它是明确说明的动力学实现，不是作者 WAMV.step 的逐位复刻，也不包含风浪、感知噪声或真实海试验证。

全队共用一个物理时钟，调度器只提供成员安排；接近、形成环带、保持、碰撞和释放均由运动积分决定。任务完成需有效成员数量、距离环带、最大角间隙连续满足要求；中断重新计时。碰撞包括队内、跨联盟、空闲艇及未完成目标。目标确认后退出任务与碰撞集合，成员按原位置、速度释放。晚到的增援成员不会强制推迟已有有效成员的完成。

碰撞与保持监测在积分子步的线性弦上处理阈值穿越，不能等同于连续非线性 ODE 的精确事件解。完成时间记录在检测子步末端，延迟不超过一个积分子步；事件先后接近这个分辨率时需要步长敏感性验证。

基本环形引导使用径向收敛和切向方位跟随，并保留距离分离与速度对齐。不通过直线追逐对面参考点穿过目标中心；不增加长时域轨迹搜索。空闲艇默认采用公开的驻点速度伺服，也可配置为零推力漂移，二者都参与碰撞检查。待命不是学习动作，也不进入控制策略的回放。不承诺规则引导或驻点行为无碰撞。

## 可调整内容

`configs/marine.yaml` 统一定义物理系数、积分与控制周期、成员上下限、环带、保持时间、安全间距、总时限、调度周期、参考坐标系、目标运动、海流、场景规模、课程和两层学习参数。三至六艇只是默认设置；修改规模上限会改变观测容量，必须建立新实验和对应权重。

训练、开发、测试使用独立随机流。课程逐步改变初始接近难度与目标运动强度，后期包含多目标场景；评估不使用课程难度。配置中的目标运动参数只用于环境积分，不作为隐藏模式提供给策略。配置改变是新实验，不允许用改变后的条件重新解释旧结果。

默认控制预算为100万步、预热5万步、批量4096、每环境步一次更新。不是宣称这些设置最适合新任务；它们可在开发实验中调整。`configs/marine_diagnostic.yaml` 是短预算集成配置，仍使用完整512/128宽度网络，但较小批量与更短课程只用于验证运行链路，不能称为已收敛基线。

## 使用

在仓库根目录运行。Git方式需要 `git submodule update --init --recursive`；附带完整refs的ZIP无需再次下载。安装 `requirements.txt`。

```bash
# 真实海上物理运行：不需要学习权重的规则控制和距离调度对照
python maritime.py evaluate --config configs/marine.yaml --out results/marine/boids --count 14

# 分别独立训练三类基础控制，无教师数据和行为克隆
python maritime.py train-control --config configs/marine.yaml --mode fusion --out results/marine/fusion --seed 41
python maritime.py train-control --config configs/marine.yaml --mode sac --out results/marine/sac --seed 41
python maritime.py train-control --config configs/marine.yaml --mode residual --out results/marine/residual --seed 41

# 固定海上下层控制，训练条件序列联盟分配
python maritime.py train-scheduler --config configs/marine.yaml --lower results/marine/fusion/actor.pt --out results/marine/allocation --seed 41

# 完整两层闭环，任务时间由物理执行决定
python maritime.py evaluate --config configs/marine.yaml --checkpoint results/marine/fusion/actor.pt --scheduler results/marine/allocation/actor.pt --out results/marine/joint_dev --count 28
```

不指定 `--lower` 时，上层明确以Boids为固定下层，用于单独检查调度机制，不冒称使用训练后的融合控制。`--stop-at` 只分段执行，不压缩配置中的课程预算。续训必须指定原配置、模式、种子和 `--resume 路径/latest.pt`，使用新输出目录；支持CPU和可用CUDA设备。

控制恢复包含网络、目标网络、优化器、温度、回放、随机数、实际在途世界和下一调度时刻。调度在完整POMO组之间恢复，未更新的整组轨迹随检查点保留。精确续训要求相同源码、数值环境和配置。推理用actor.pt，不创建回放池。检查点仅从可信来源加载。

评估输出每回合的场景、配置、物理轨迹、实际动作、融合权重、保持进度、完成/派遣事件和失败类别。成功耗时只在成功回合统计，全部失败保留。汇总不会用成功回合均值掩盖低完成率。

## 可用与成熟的区别

本轮的实际执行范围见 `VALIDATION_MARINE.json`。它应回答代码是否运行、梯度是否更新、真实任务是否接续及恢复是否一致；不以测试条数替代行为质量。

长期学习曲线、独立训练种子的稳定性、复杂多联盟的碰撞与超时、调度对规则对照的收益、积分步长敏感性仍需要实测。没有设定必须由某个算法获胜的范围，也没有据这些短实验宣称底座成熟或创新已经成立。

## 来源

- ARBoids: taojy687/ARBoids, commit 67bfd8577c94b1e3a52deca4e77006eba1739c82.
- HeteroMRTA: marmotlab/HeteroMRTA, commit db51e29535e34bcaa8cb75f70be3fd28b0027988.
- 碰撞/保持的线性弦几何沿用本项目a141af7版本的env/geometry.py并推广最小有效成员数；没有接回旧控制器。
- 三自由度模型形式参照 Fossen's Marine Craft Model，参数来源单独标明。

上述两份作者源文件与许可证均保留。原生入口 `train.py`、`evaluate.py`、`heteromrta.py` 继续用于参考；自己的海上执行统一从 `maritime.py` 进入。
