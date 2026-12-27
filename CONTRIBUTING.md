# 组员操作指南 · 从下载到交给负责人检查

**第一次把整个代码仓库克隆到自己的电脑，以后在原文件夹里工作。** 每人只提交自己负责的文件。负责人收到一个 GitHub 链接，就能看到你改了什么。

[当天任务](docs/03_DSH执行任务书/README.md) · [DSH 项目认知](docs/03_DSH执行任务书/项目认知.md) · [归档规则](docs/06_成果与验收/README.md)

## 1　第一次下载

使用自己的 GitHub 账号接受仓库邀请。仓库公开，能看到文件不代表有权限推送。Windows 安装 [Git](https://git-scm.com/downloads/win) 后，在自己准备存放项目的**上级目录**打开 PowerShell。

```powershell
git --version
git clone https://github.com/Zyvven/ECG-insight.git
Set-Location ECG-insight
git status -sb
git remote -v
```

看见 `main`、根目录的 README.md 和 docs 文件夹，且 origin 指向本仓库，就选这个 **ECG-insight 根目录** 作为 DSH 工作目录。

- 已经用 Git 克隆过就打开原目录，不要重复克隆。根目录运行 `git status -sb` 查看状态。
- “Download ZIP”适合只读预览，解压目录缺少 Git 历史。若已经在 ZIP 上改了东西，保留原目录，另选空位置克隆，再只复制自己修改的业务文件。不要覆盖整个文件夹。
- 仓库中没有 PTB-XL 原始数据、权重或本机依赖。Day05 按[当天总览](docs/03_DSH执行任务书/Day05/README.md)复用昨日数据与环境，文件按[交接清单](docs/03_DSH执行任务书/Day05/交接与验收.md)私下传递。报告、PPT、截图及预测明细都放在本地 artifacts/ 下。

## 2　切到自己的工作分支

`main` 存放大家共同使用的版本。分支是你的工作副本。**三个角色的命令只执行自己的一行。** 以下是 Day05 分支。第四天的 PR 已合并，先按[Day05 开工说明](docs/03_DSH执行任务书/Day05/README.md)同步 main。

| 角色 | Day05 首次开工 | 发起 PR 的快捷入口（推送成功后使用） |
|---|---|---|
| A · 数据与训练 | `git switch -c feat/day05-inference` | [A 的改动](https://github.com/Zyvven/ECG-insight/compare/main...feat/day05-inference?expand=1) |
| B · Web | `git switch -c feat/day05-web` | [B 的改动](https://github.com/Zyvven/ECG-insight/compare/main...feat/day05-web?expand=1) |
| C · 评估与整合 | `git switch -c feat/day05-evaluation` | [C 的改动](https://github.com/Zyvven/ECG-insight/compare/main...feat/day05-evaluation?expand=1) |

已经有本地分支就去掉 `-c`。用 `git branch --show-current` 确认分支。若只在远端有同名分支，先 `git fetch origin`，确认是自己的分支再切换。遇到未知修改或同名分支冲突，保留文件并联系负责人。

## 3　把任务交给 DSH

从[当天入口](docs/03_DSH执行任务书/README.md)进入自己的岗位文件，复制开头的指令。它会先让 DSH 读项目认知、[通用执行规范](docs/03_DSH执行任务书/DSH通用执行规范.md)、当天总览和个人任务。你不必转发整段聊天记录。

正常情况下连续开发、自测，完成后本人核对再交审。遇到 DSH 解决不了的问题，要求它及时说明错误、尝试和需要的帮助。本人按需联系相关成员，其他独立任务继续。新会话交代当前岗位、进度和上次反馈。

## 4　检查并推送自己的改动

先运行以下命令。第一行应显示自己的分支，若是 main 就先停下。检查变更列表，尤其是新文件。真实波形、患者信息、逐条预测、凭据、权重、依赖目录、带个人信息的截图都不能推送。

```powershell
git status -sb
git diff
```

以下为 Day05 示例，按实际修改逐个选择。没有生成的文件去掉，绘图脚本和运行说明按岗位单独加入。B 先检查 web/ 中没有另一个 .git 目录，也没有环境文件。

| 角色 | 加入本次提交 |
|---|---|
| A | `git add -- fetch_data.py predict_test_set.py src/frozen_inference.py tests/test_fetch_data.py tests/test_frozen_inference.py` |
| B | `git add -- app.py src/results.py tests/test_app.py tests/test_results.py web/src/ web/tests/ web/README.md` |
| C | `git add -- evaluate.py src/final_evaluation.py tests/test_final_evaluation.py` |

```powershell
git diff --cached --stat
git diff --cached
```

以上两条查看本次真正要交的文件和内容。看完再执行下面的命令，把提交说明替换为自己的实际工作。首次推送时按提示登录本人的 GitHub 账号。

```powershell
git commit -m "Day05 B 接入只读测试结果并区分验证集"
git push -u origin HEAD
git rev-parse --short HEAD
```

最后一行给出的短编号用于识别本次版本。若 push 报错，说明还未成功交到远端。先核对账号、邀请和分支，不要强推。DSH 可以协助准备命令，需本人明确同意后才执行提交或推送。

## 5　发起一次 PR，后续修改沿用它

PR（Pull Request）是请别人检查并合并你这次改动的页面。它本身不会把代码合进 main。

1. 点上面自己角色的快捷入口，或进入 [Pull requests](https://github.com/Zyvven/ECG-insight/pulls) → New pull request。核对 **base 为 main，compare 为自己的分支**。检查 Files changed。
2. 标题可写 `[Day05][B] 验证与测试分开展示`。按模板填写日期与岗位、复现步骤、实测结果和待验项。B 的真实波形截图留在本地，按需私下交给负责人，不放进公开 PR。
3. 点 Create pull request，确认目标分支和最新提交号。到这里就交审完成。不要点 Merge。无需向群里贴链接、发进度或另写日报。
4. 需要返工时在同一分支修改、测试、提交，再执行 `git push`，更新原 PR 说明与提交号即可。

如果同伴正在等某个文件，文件通过自检后及时私下交接，不必等到开 PR。真实数据和内部链接不写进 PR。

## 6　负责人怎样审，下一次怎样更新

负责人从 [GitHub 的 PR 列表](https://github.com/Zyvven/ECG-insight/pulls) 查看当天提交，把 PR 编号和待验内容交给 Codex 主会话。可附上短提交号。

> 请审查 ECG-insight 的 PR #编号，Day05 B。核对最新提交号、文件范围、页面与测试汇总是否一致、测试页是否只读，能复测的项目实际复测。给出通过、需要修改或受阻的结论和依据，先不要合并。

审阅由负责人发起。Codex 不会自动看到群聊或持续监听仓库。每次按指定提交检查，未能复现的部分单独注明。当日验收后由负责人确认合并。C 的成果也需另一名组员复核。

**上次 PR 仍未合并**：留在自己的原分支继续，不要重建分支。只读最新任务书时用 `git fetch origin main`，再执行 `git show "origin/main:docs/03_DSH执行任务书/Day05/README.md"`。文档更新无需把 main 合入开发分支。代码有冲突时由负责人协调，禁止用重置覆盖本地工作。

**上次 PR 已合并，准备新任务**：在原目录检查 `git status -sb`，确认没有未提交改动后逐条执行。新分支名按新任务书填写，不要复用已合并的旧分支。

```powershell
git switch main
git pull --ff-only origin main
```

## 7　交给老师时

日常开发不用互传项目压缩包。最终由负责人按[课程交付清单](docs/02_成员分工/README.md)统一打包代码、环境说明、已验收的权重与配套参数、报告、PPT 和视频。公开仓库的 ZIP 不能直接替代课程包。权重与未公开材料通过组内渠道单独交接，原始 PTB-XL 从官方获取。

参考 [GitHub 创建 PR 的说明](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/creating-a-pull-request)。
