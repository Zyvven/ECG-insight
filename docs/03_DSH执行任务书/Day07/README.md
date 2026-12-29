# Day07 · 12 月 30 日｜把老师收到的那份作业验收完

**今天的终点是能解压、能复现、能讲清楚的课程作业。** 12 月 31 日截止，今天先完成可交版，留出上传和返工时间。具体时刻、上传限制与组内署名规则由 C 对照老师最新通知核实。

| 岗位 | 马上做 | 交付给谁 |
|---|---|---|
| [A · 代码包验收](A.md) | 在自己电脑的空目录解压候选代码包，按里面的 README 重算成绩 | 给 C 核验版本、差异和通过或受阻结论 |
| [B · PPT 定稿](B.md) | 用 C 发来的 12 页修订版核对内容和离线放映效果 | 先交 C 可编辑 PPT 和逐页标题，便于准备讲稿。再交演示步骤和备用截图 |
| [C · 报告与总交付](C.md) | 发代码包给 A，私下给 B 修订版 PPT，核对 10 页报告 | 收到 PPT 后由负责人协调 Codex 写讲稿，小组自行录音录屏，C 装包并复查 |

## 开工只需要两次定向交接

1. C 把 `artifacts/day07/handoff/Day07_code.zip` **私发 A**。这是已经合并的 `440110d` 代码、模型和说明。A 有训练时的完整数据，优先复用。A 用平时的电脑即可。B 沿用原网页环境，无需接收代码包。
2. C 私发 B `artifacts/day07/materials/B/02_汇报PPT.pptx`。封面和第 9 页已改好。B 在放映模式下检查并确认最终文件，有问题再另存修正。PPT 确认后尽快通知 C 写讲稿，不等 PR 或全员收工。私有成品不要上传 GitHub。

[交接与验收](交接与验收.md)中有代码包哈希、禁止入包清单、四组核对数和验收顺序。**原始素材保留，另存成品。** 不重训、不改门槛、不增加模型或新页面。发现成绩矛盾先停受影响的步骤，保留证据。公开文件和私下材料分别验收。

## 同步最新 main，再开当天分支

在项目根目录逐条执行，确认工作区干净、远端为 Zyvven/ECG-insight。上次有未提交改动时停下保留现场。不要用 reset、强推或清理本地成果来解决冲突。

```powershell
git status -sb
git remote -v
git fetch origin
git switch main
git pull --ff-only origin main
git merge-base --is-ancestor 440110d HEAD
git status -sb
```

祖先检查应返回 0，并能打开 Day07 文档。只执行自己一行，已有分支直接切回。然后把岗位页开头的整段话交给 DSH。

| 岗位 | 首次建分支 | 本人核对后发起 PR |
|---|---|---|
| A | `git switch -c feat/day07-package` | [A 的 PR](https://github.com/Zyvven/ECG-insight/compare/main...feat/day07-package?expand=1) |
| B | `git switch -c feat/day07-slides` | [B 的 PR](https://github.com/Zyvven/ECG-insight/compare/main...feat/day07-slides?expand=1) |
| C | `git switch -c feat/day07-delivery` | [C 的 PR](https://github.com/Zyvven/ECG-insight/compare/main...feat/day07-delivery?expand=1) |

今天每人一个 PR，放可公开的验收说明，返工更新原 PR。无中途打卡或群内日报。三人可以并行工作。视频必须等 PPT 稳定后录，整包验收等四件齐全再做。脚本和网页沿用联合复核版本。任何影响实际运行文件的修正都需要重新生成候选代码包、重新核对相应步骤。

[项目认知](../项目认知.md) · [通用规范](../DSH通用执行规范.md) · [提交指南](../../../CONTRIBUTING.md) · [课程包运行说明](../../06_成果与验收/课程包运行说明.md)
