# v1.2-foundation（进行中，未发布）

六个独立主训练任务均已完成原定预算，均未达到预登记平台要求。fusion seed 41、73、109 在400k末点的100场景 dev 检查分别安全完成48、72、61回合；纯 SAC 三种子在600k末点分别为0、0、1回合。正式单目标评测 **0 回合**、多目标评测 **0 回合**，最终数据集尚未执行采集。开发诊断不计入正式验收。

当前进行两项独立开发试验：扩展外部障碍物理观测的混合任务配对训练，以及纯 SAC 在冻结训练库内的场景采样课程。二者均有事前固定预算与判定标准，均未被采用为发布主模型；不修改冻结场景、自然时限、物理模型或安全滤波器。

当前 [验收状态](acceptance_gates.json) 由 `grouped_acceptance({}, {}, release_ready=False)` 生成，七组均按证据缺失关闭发布。这里的 FAIL 表示完整发布证据尚未提交，**不表示已经实测得到七项性能失败**，也不否定已保留的工程检查记录。

进展与判断见 [研究计划](RESEARCH_PLAN.md)。[v1.1 原报告](baselines/archived_v11_release/FOUNDATION_REPORT.md) 和 [v1.1 原门禁](baselines/archived_v11_release/acceptance_gates.json) 已逐字归档，其 SHA-256 记录在当前验收状态中；历史 PASS 不适用于 v1.2。最终实测报告生成器将替换本说明。
