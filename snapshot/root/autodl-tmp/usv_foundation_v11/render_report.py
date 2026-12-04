"""Generate the delivery report from measured JSONL/CSV records."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent

def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

def generate():
    run = ROOT / "results/research"
    rows = list(csv.DictReader((run / "summary.csv").open()))
    episodes = list(csv.DictReader((run / "episodes.csv").open()))
    pairs = list(csv.DictReader((run / "paired.csv").open()))
    lower = lines(run / "lower_train.jsonl")
    upper = [r for r in lines(run / "upper_train.jsonl") if r.get("event") == "update"]
    audit = json.loads((run / "audit.json").read_text())
    source = json.loads((ROOT / "results/source_check.json").read_text())
    assert audit["episodes"] == len(episodes)
    finish = next(x for x in reversed(lower) if x["record"] == "finish")
    rollouts = [r for update in upper for r in update["rollouts"]]
    methods = {"shared_SAC": "共享 SAC + Boids", "attention": "注意力调度", "nearest": "最近距离"}
    report = [
        "# APF 动态海洋观测：真实运行结果", "",
        "本报告由 render_report.py 读取本项目 JSONL、CSV 和轨迹审计生成。未使用旧合作浮标、广播泊位或预定测线实验的指标。",
        "", "## 本次执行范围", "",
        f"底层完成 {finish['step']:,} 个环境交互步、{finish['vessel_transitions']:,} 条艇级经验、{finish['updates']:,} 次 SAC 更新，耗时 {finish['elapsed_seconds']:.2f} 秒。",
        f"上层完成 {len(upper)} 个训练迭代，每场景 β={upper[0]['beta']}，累计 {len(rollouts)} 个完整物理回合；其中 {upper[-1]['optimized_updates']} 次产生非零梯度优化。训练终态：{dict(Counter(x['reason'] for x in rollouts))}。",
        f"正式留出评估 {len(episodes)} 回合，场景种子 76001–76020；训练场景种子由单独 RNG 生成。下表各行分母均为实际回合数。",
        "原版最小执行、等权重网络对照、Linux 一键 smoke、权重重新加载、正式配对评估和轨迹审计均已完成。百万步长配置已提供，未在本次执行；未声称收敛或方法优越性。",
        "", "## 留出指标", "",
        "完成率只计整回合安全完成；任何艇艇或艇标碰撞均计失败。用时列只统计成功回合，失败时 makespan 为空；全部回合停止时间另存 summary.csv。",
        "",
        "| 艇数 / 目标数 | 方法 | 安全完成 | 安全完成率 | 碰撞率 | 成功回合平均用时 (s) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        duration = f"{float(row['success_mean_makespan_s']):.2f}" if row["success_mean_makespan_s"] else "—"
        report.append(f"| {row['n_usv']} / {row['n_targets']} | {methods[row['method']]} | {row['successes']}/{row['episodes']} | {100*float(row['safe_completion_rate']):.1f}% | {100*float(row['collision_rate']):.1f}% | {duration} |")
    report += ["", "两个调度器共享初始条件和外源海流随机过程。目标 APF 受实际艇轨迹反馈，因此两种调度的目标路径可以不同。成功条件均值不能当作全体配对平均收益。"]
    for fleet in [(6, 3), (9, 4)]:
        selected = [float(x["attention_minus_nearest_s"]) for x in pairs if (int(x["n_usv"]), int(x["n_targets"])) == fleet and x["attention_minus_nearest_s"]]
        if selected:
            report.append(f"{fleet[0]} 艇 / {fleet[1]} 目标共同成功配对 {len(selected)} 个，注意力减去最近距离的平均 Makespan 差为 {mean(selected):+.2f} 秒。")
    report += [
        "",
        "本次注意力调度在 6/3 场景的完成数略高，在 9/4 场景低于最近距离，且成功回合明显更慢。结果支持双层闭环可运行，不支持学习调度更优的结论。单个训练种子、每配置 20 个留出种子的样本不能替代后续多种子及长周期研究。",
        "", "## 物理与来源复核", "",
        f"正式评估记录 {audit['recorded_policy_steps']:,} 个控制步、{audit['physics_substeps']:,} 个物理积分子步、{audit['scheduling_events']:,} 个事件、{audit['rings_verified_at_confirmation']} 次符合判据的目标确认。",
        f"{audit['episodes_with_parallel_coalitions']} 回合出现并行联盟；即时再分配成员计 {audit['immediate_reassignments']} 次，增派事件 {audit['reinforcement_events']} 次。逐事件分配前后六维艇状态的最大变化为 {audit['max_pose_change_during_dispatch']}；所有任务用时来自物理时钟。",
        f"原 WAM-V 与移植船模的最大状态误差为 {source['ARBoids']['max_abs_ported_state_difference']:.3g}。Actor/双 Critic 在等权重与原邻艇特征零扩展下对照 3–6 艇；注意力概率最大差为 {source['HeteroMRTA']['ported_probability_max_abs_difference']:.3g}。",
        "原 ARBoids TADEnv 实际 reset 并执行 AdaRes 物理步进；原 HeteroMRTA 环境载入官方 best_model 并完成一次原版分配。该最小路径检查不等于运行原论文全套实验、Ray 训练或 ROS/Gazebo。",
        "保持判据处理数值积分线段内部的环带/角阈值穿越，安全检查覆盖跨联盟的相对线段最近距离。审计解析样例包括 300° 跨零缺口、环带内部失效后的计时重置和跨联盟交叉碰撞，样例不计入经验成功率。",
        "", "## 必要适配与限制", "",
        "CFM 保留开放任务数量约束、能力/人数掩码、受阻决策重排，并映射为同型 3–6 艘联盟。原论文把未来决定回填到过去时刻的做法与反馈 APF 目标和真实物理闭环冲突；本工程采用当前事件时刻生效的因果适配，不宣称逐字保留历史回填。详见 docs/CFM.md。",
        "Boids 保留全部原分力，目标引导改为瞬时径向和相邻角缺口均衡；分离公式的净距参数适配为 r_safe+0.5 m。力到推力接口加入纵荡和艏摇阻尼以实现持续保持。MOE、Decision、Adapter、联合动作双 Q 和注意力主体未缩减。",
        "融合控制器成功率不能单独证明 SAC 相对 Boids 的收益。本次未做学习组件增益的严格消融；开发日志可见 Adapter 在部分训练阶段趋向很小的 DRL 权重。",
        f"底层实际训练记录 NumPy {lower[0]['numpy']}；原仓核查与上层/评估使用 NumPy 1.26.4。版本逐阶段保留于日志，复现入口为兼容原版代码固定 1.26.4。",
        "", "## 权重、日志与图", "",
        "- 底层完整 checkpoint（网络、优化器、温度、回放）：results/research/lower.pt",
        "- 上层完整 checkpoint（注意力策略、优化器、冻结控制器指纹）：results/research/upper.pt",
        "- 训练：results/research/lower_train.jsonl、upper_train.jsonl；配置：configs/research.json",
        "- 每回合结果：episodes.csv；汇总与置信区间：summary.csv；配对结果：paired.csv",
        "- 全部逐步轨迹与事件：results/research/traces/*.npz、*.jsonl",
        "- 图：results/research/figures/single_tracks.png、batch_tracks.png、handoff.png；同名 PDF 可用于论文排版",
        "- 原版检查：results/source_check.json；正式审计：results/research/audit.json；快速运行：results/smoke/",
        "- 开发失败与日志：results/development_interface_failure/、results/execution_logs/、controller_development*.json；不进入正式评估分母。",
        "",
        "大文件与完整轨迹随 GitHub Release 的 usv-marine-monitoring-artifacts.tar.gz 提供。源码仓保留训练日志、指标、来源核查和图。在工程目录下载并解压：",
        "",
        "    gh release download apf-ring-base-20261201 --repo Yanlululu/maritime-coalition-sim --pattern usv-marine-monitoring-artifacts.tar.gz",
        "    tar -xzf usv-marine-monitoring-artifacts.tar.gz",
        "    bash reproduce.sh evaluate runs/reloaded-evaluation",
        "",
        "仓库及发布包沿用账号已有的私有访问权限，下载需要仓库读取权限。",
    ]
    (ROOT / "RESULTS.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"episodes": len(episodes), "lower_updates": finish["updates"], "upper_iterations": len(upper),
                      "upper_optimized_updates": upper[-1]["optimized_updates"], "upper_rollouts": len(rollouts),
                      "report": "RESULTS.md"}))

if __name__ == "__main__":
    generate()
