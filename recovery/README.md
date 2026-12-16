# 多无人艇研究现场恢复

这是 2026 年 12 月 16 日保全的开发快照。主线最后一个正式版本为 `v1.1-foundation`。本快照保留暂停中的工作、失败结果和不完整的实验，不代表 `v1.2-foundation` 通过验收。

## 在新电脑上恢复

使用 Linux x86-64 或 Windows 的 WSL2 Ubuntu。原机是 Ubuntu 22.04，建议在 22.04 或 24.04 上恢复。准备 Git、Python 3.10 以上、GitHub CLI 和有私有仓库读取权限的账号。默认恢复建议留出 40 GiB 空间。保留全部历史文件的额外副本时建议留出 50 GiB。原始参考库区分大小写，WSL2 内请使用 `$HOME` 下的 Linux 文件系统。

在新目录里登录 GitHub，下载恢复工具及校验文件。已经登录时可省略登录命令。

```bash
gh auth login --hostname github.com --web
mkdir -p "$HOME/usv-bootstrap"
cd "$HOME/usv-bootstrap"
gh release download v1.2-dev-snapshot-20261216 --repo Yanlululu/maritime-coalition-sim \
  --pattern 'recover-usv.pyz' --pattern 'recover-usv.pyz.sha256'
sha256sum -c recover-usv.pyz.sha256
python3 recover-usv.pyz --dest "$HOME/usv-recovered" --jobs 8
```

也可从[源码快照分支](https://github.com/Yanlululu/maritime-coalition-sim/tree/snapshot/v1.2-dev-20261216)的根目录使用 `python3 recovery/restore.py --dest "$HOME/usv-recovered" --jobs 8`。两种入口使用相同的清单。程序只向 GitHub 请求私有仓库资源。原训练服务器、旧电脑、上游作者仓库和额外的 Python 包下载服务均无需连接。

下载中断后重复同一条命令即可。恢复过程校验完整分卷、逐文件内容、Git 引用与工作区状态，在隔离的 CPU 环境里实际加载两个训练批次的九个检查点。它不会更新参数、开始仿真、生成留出集或执行正式评测。运行结果保存在 `$HOME/usv-recovered/.recovery/verification.json`。

## 恢复的内容

| 目录 | 内容 |
| --- | --- |
| `server/usv_foundation_v12/` | 训练服务器的研究目录，含代码、冻结场景、检查点、经验回放、训练日志、轨迹、负结果、检查记录与暂停状态 |
| `server/usv_v12_external_cache/` | 当前实验使用的外部注意力模块缓存 |
| `workstation/work/foundation_v12/` | 还原原始 Git 工作区。HEAD 是 `745a1d8`，暂存区保持原样。46 项修改、16 项删除、1,852 个未跟踪文件均为有意保留的现场状态 |
| `workstation/work/`、`workstation/outputs/` | 调试与编排脚本、开发图表、交接文件、被 Git 忽略的检查结果及本机报告 |
| `bundles/` | 开发源码提交 `623c290` 及其主线历史、两个独立上游 Git 包和原工作区清单。恢复时自动填入四个固定 Git 子模块路径 |
| `runtime/` | 可迁移的 Linux Python 3.12.3 运行时、PyTorch 2.12.1+cu130 和依赖，精确版本见 `environment.json` |
| `history/` | 三批此前移出服务器的实验文件，按原始相对路径保留。v1.2 文件 2,778 个，旧版本检查点 6 个 |
| `.recovery/` | 恢复清单、逐文件索引以及本次恢复的验证记录 |

工作区副本用于回看原状态。需要干净的开发代码时，可从已经恢复的 Git 包检出独立目录，无需连接原始主机。先保留原工作区，避免对其运行清理或重置命令。

```bash
D="$HOME/usv-recovered"
git -C "$D/workstation/work/foundation_v12" status --short
git clone -b snapshot/v1.2-dev-20261216 "$D/bundles/research.bundle" "$HOME/usv-source"
```

Git 包固定到采集源码的提交。快照分支随后添加的恢复文档及验证报告在 GitHub 上。仅克隆仓库可以获取已提交代码，权重等附件由恢复程序通过 Releases 拉取。

## 检查恢复结果

```bash
D="$HOME/usv-recovered"
cd "$HOME/usv-bootstrap"
python3 recover-usv.pyz --dest "$D" --verify-only
cat "$D/server/usv_foundation_v12/acceptance_gates.json"
cat "$D/.recovery/verification.json"
```

`--verify-only` 使用本地恢复索引，再次逐文件校验并加载检查点，适合在进行任何新实验前使用。若恢复时指定了 `--rehydrate` 或 `--core-only`，复核时也带上相同选项。启动随附解释器前，程序会拒绝运行时和服务器研究目录中未列入清单的文件及链接。建议把新实验和输出放到独立目录，保留这份原始现场。若只需查看清单与状态，可直接阅读本目录的 `snapshot.json`。

## 命令选项

| 选项 | 用途 |
| --- | --- |
| `--dest PATH` | 指定全新的目标目录。支持在相同快照的中断现场继续 |
| `--jobs N` | 并发下载数，取值 1 至 32，默认 6 |
| `--cache PATH` | 缓存目录，默认取与目标并列的 `目标目录名.downloads` |
| `--history-cache PATH` | 把旧归档的下载缓存放到另一块磁盘 |
| `--download-only` | 仅下载并核对分卷，可在联网电脑预取 |
| `--offline` | 只使用已下载的文件，不连接 GitHub。将工具和缓存拷到另一台 Linux 电脑即可恢复 |
| `--verify-only` | 在完整恢复目录复核，无需下载缓存 |
| `--core-only` | 只恢复现场、参考代码及环境，跳过此前移出的三批历史文件 |
| `--rehydrate` | 在 `history/` 外再复制 2,778 个已移出的 v1.2 文件，补回服务器项目原路径，增加约 6.34 GB。仅在路径空缺或内容完全一致时操作 |
| `--include-prior` | 额外取回此前基础工程、v1.0、v1.1 的归档附件及旧冷存储中本项目的两个数据包，按标签放在缓存的 `prior/` 下，单独保存 |

## 研究状态和使用边界

- 最近的工程门禁记录为 1 项通过、6 项未通过。正式单目标评测为 0/4,800 回合，多目标为 0/2,400 回合。最终 Ch4、Ch5 仍未采集。快照中保留了管道验证用的小样本。
- 第三轮主训练共同到达 70 万步时，多目标开发集共 96 批，完成 0 批、碰撞 46 批、超时 50 批。80 万步仅两个种子有记录，共 64 批，完成 0 批、碰撞 30 批、超时 34 批。两个口径分开保留。
- 进入 `server/usv_foundation_v12/results/v12/` 可查看 `main_training_attempt002/` 和 `main_training_attempt003/`。前者的完整模型包括三个纯 SAC 和三个融合控制器，后者保留三条融合训练线。每个目录下的 `lower.pt` 含模型、优化器、随机数状态与经验回放。单独的 actor 权重只适用于推理。
- 第三轮种子 41、73、109 的持久化步数依次为 840,000、800,000、780,000。相应日志最后步数为 840,363、806,000、792,182。未写入检查点的内存状态和活动中的仿真世界无法从日志重建。原程序续训时从新回合开始，保留回放与优化器。恢复程序只核对续训来源并载入状态，不会自动续训。
- 第二轮的源代码与第三轮不同。恢复时使用 `main_training_attempt002/verified_training_core.tar.gz` 内的原始 20 个模块，第三轮使用 `main_training_attempt003/code/` 的 31 个模块。验证流程重定位 train、dev 路径，校验三个场景库的原始清单与模型身份。保留原始记录里的绝对路径以便溯源。
- 旧工作区的 SSH 编排脚本保留用于追溯，不应直接当作新机器的启动入口。操作系统、显卡驱动、登录态、密钥、编辑器会话、临时缓存与已经停止的进程不随归档迁移。GPU 驱动由新机器提供。恢复验收使用 CPU，不要求安装 NVIDIA 显卡。
- 如需给脚本指定解释器，可在当前终端执行下列命令。它们只检查运行环境。

```bash
D="$HOME/usv-recovered"
cd "$D/server/usv_foundation_v12"
LD_LIBRARY_PATH="$D/runtime/lib" "$D/runtime/bin/python3.12" -B -c 'import torch, numpy; print(torch.__version__, numpy.__version__)'
```
