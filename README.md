> 论文底座开发入口：[`README_THESIS.md`](usv_marine_monitoring_base/README_THESIS.md)。本分支新增统一截止时刻、真实闭环故障修复、任务控制训练及候选配置学习/搜索。旧 v1.2 文件和结果保留历史含义；新结果不写回旧验收表。先阅读新入口区分两套协议。

# 多无人艇协同观测与动态联盟调度

当前进度为 **v1.2 开发暂停**。最新正式版本为 [v1.1-foundation](https://github.com/Yanlululu/maritime-coalition-sim/releases/tag/v1.1-foundation)。本仓库的主分支保留当前研究代码、冻结场景和恢复工具。

## 在新电脑上接手

需要能读取此私有仓库的 GitHub 账号。使用 Linux x86-64 或 WSL2 Ubuntu，在 Linux 文件系统内准备 Git、GitHub CLI、Python 3.10 以上版本和至少 40 GiB 空间。

在空目录运行以下命令。已登录 GitHub CLI 时可跳过第一行。

```bash
gh auth login --hostname github.com --web
gh release download v1.2-dev-snapshot-20261216 -R Yanlululu/maritime-coalition-sim -p 'recover-usv.pyz'
echo '010900d31754cb28f229d999168837d4975ba738988130ae411840262065aba3  recover-usv.pyz' | sha256sum -c - &&
  python3 recover-usv.pyz --dest "$HOME/usv-recovered" --jobs 8
```

恢复工具会从 GitHub 下载约 13.61 GB 的附件，重建原工作区、研究目录、参考源码和 Python 环境，校验文件并在 CPU 上加载九个训练检查点。恢复后从 `$HOME/usv-recovered/server/usv_foundation_v12/` 查看实验，另建目录开展新工作。只执行 `git clone` 可以获取当前代码，模型和完整日志需通过上面的命令下载。

[换机说明](recovery/README.md) · [恢复包](https://github.com/Yanlululu/maritime-coalition-sim/releases/tag/v1.2-dev-snapshot-20261216) · [独立恢复记录](recovery/RESTORE_VERIFICATION.json)

## 研究进度

| 入口 | 内容 |
| --- | --- |
| [工程](usv_marine_monitoring_base/) | 三自由度仿真、融合控制、事件驱动调度、数据采集与 55 项核心测试 |
| [研究记录](usv_marine_monitoring_base/RESEARCH_PLAN.md) | 检查点、已知问题、接续边界与历史记录 |
| [开发评测](evidence/) | 逐回合索引、来源校验及分组核对 |
| [验收状态](usv_marine_monitoring_base/acceptance_gates.json) | 1 项通过，6 项未通过。正式评测仍为单目标 0/4,800 和多目标 0/2,400 |
| [参考仓库](refs/) | 固定到原提交的 ARBoids 和 HeteroMRTA |

[原始工作区快照](https://github.com/Yanlululu/maritime-coalition-sim/tree/v1.2-dev-snapshot-20261216)保全当时的文件布局和完整试验记录。主分支已移除旧版工程副本、过期配置和历史发布输出。恢复时请保留快照及其所引用的 [GitHub Releases](https://github.com/Yanlululu/maritime-coalition-sim/releases) 附件。
