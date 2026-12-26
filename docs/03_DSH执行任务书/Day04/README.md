# Day04 · 12 月 27 日｜能少漏掉多少，又会多报多少？

昨天的普通模型在验证集上遇到 268 条标有 HYP（肥厚）的心电图，只找到了 83 条，漏了 185 条。今天试两种办法。**训练时让漏掉少见标签的代价更高，答题时给五个标签分别定门槛。** 前一种需要再训练一次，后一种直接用已有分数。两种办法都可能带来更多误报。

| 岗位 | 现在就能开始 | 今天交什么 |
|---|---|---|
| [A · 训练](A.md) | 复用昨天的数据，检查普通模型是否留存 | 一个加权模型、完整验证表、两套模型文件的校验值 |
| [B · Web](B.md) | 用昨天的界面和人工测试数据接通实验结果页 | 能看四组结果、切换类别、解释漏报和误报变化的页面 |
| [C · 评估](C.md) | 先用昨天普通模型的验证表开发和自测 | 两套门槛、四组验证成绩、测试前待核对清单 |

**只用验证集。** 这是在同一批题上选门槛再看效果，不能当最终测试成绩。今天不读取 fold 10 波形，不做测试推理。四组全部保留，改善、持平、变差都照实记录。

## 开工只做这几步

继续用原文件夹。Day03 三个 PR 都已合并。先确认第一行没有待处理的改动，远端是 Zyvven/ECG-insight，再逐行继续。工作区不明、分支冲突或命令失败先保留现场，别删文件或重置。

```powershell
git status -sb
git remote -v
git fetch origin
git switch main
git pull --ff-only origin main
git status -sb
```

只执行自己那一行，再点岗位页，复制给 DSH。已建分支就切回原分支。正常连续做，每人一个 PR，返工沿用原 PR。没有中途打卡或群内日报。

| 岗位 | 首次建分支 | 本人审核并推送后 |
|---|---|---|
| [A](A.md) | `git switch -c feat/day04-training` | [发起 A 的 PR](https://github.com/Zyvven/ECG-insight/compare/main...feat/day04-training?expand=1) |
| [B](B.md) | `git switch -c feat/day04-web` | [发起 B 的 PR](https://github.com/Zyvven/ECG-insight/compare/main...feat/day04-web?expand=1) |
| [C](C.md) | `git switch -c feat/day04-evaluation` | [发起 C 的 PR](https://github.com/Zyvven/ECG-insight/compare/main...feat/day04-evaluation?expand=1) |

> **下载不要干等。** 优先复用昨天的环境、数据和缓存，尤其是 torch 的 wheel。每 30 秒查实际进度。连续 60 秒没进展，或单个依赖预计或实际达到 3 分钟，DSH 立即在当前会话提醒本人。其他任务继续。见[下载等待约定](../DSH通用执行规范.md#下载卡住要主动提醒)。

## 四组实验怎么读

| 实验编号 | 模型目录名 | 判断规则 | 对照时只改一项 |
|---|---|---|---|
| A1 | cnn | fixed，五类均 0.50 | [昨天的基准](../../../experiments/day03/validation_summary.md) |
| A2 | cnn | tuned，普通模型自己的五个门槛 | 和 A1 比，换门槛 |
| B1 | cnn_weighted | fixed，五类均 0.50 | 和 A1 比，换训练方式 |
| B2 | cnn_weighted | tuned，加权模型自己的五个门槛 | 和 B1 比，换门槛 |

A1、B1 等是实验编号，与岗位无关。每组都用同样的 2,146 条 fold 9 记录，同样的五列 `NORM, MI, STTC, CD, HYP`。只用原始分数比较 `p >= 门槛`，最后再舍入显示。先看五类平均 F1 和各类召回率，再核对漏报 FN、误报 FP 的数量。差值统一为**后者减前者**。例如漏报 185 → 145 算 −40，误报 38 → 58 算 +20。这是举例，表示净变化。

## 私下交接，文件齐了就交，不等 PR 合并

1. **A 给 C**　两套模型分别放在 `artifacts/cnn/` 与 `artifacts/cnn_weighted/`。每套都含 `best.pt`、`config.json`、`normalization.json`、`history.csv`、`val.csv`。普通版可合用昨天的 B、C 包，重复文件必须哈希一致，只补缺项。C 读配置、历史、验证表评分，权重和标准化文件只做哈希核对。A 留好各自的 `val_before_reload.csv` 供本机复核。
2. **C 给 B**　评分核对完成后，把下方三份 JSON 放在同一个 `artifacts/day04/` 目录。B 沿用普通模型演示单条推理，四组对照只需要汇总，不用下载第二套波形或等待训练代码合并。
3. **每次交接**　本人附生成代码提交号或待提交版本标记及文件 SHA256，收件人用 `Get-FileHash -Algorithm SHA256` 核对。版本变化整套复验。缺文件及时提醒本人，人工测试与真实联调分开写。不要把模型包、成员个人信息、逐条数据、真实截图或压缩包发到公开仓库。

## B 和 C 按同一份格式开发

三个 JSON 均为 UTF-8。B 端的 `GET /api/metrics` 返回对象，键 `metrics`、`thresholds`、`manifest` 分别对应下表三个文件的完整内容。服务只读本地文件。页面不得读取逐条预测或重新选门槛。

| 文件 | 必须提供的结构 |
|---|---|
| `metrics.json` | `val → 模型名 → fixed / tuned → 五类及 macro、micro`。沿用 Day03 叶子字段，五项指标用小写 `auroc, auprc, precision, recall, f1`。每类和 micro 含整数 `tp, fp, tn, fn`。 |
| `thresholds.json` | 根键 `split="val"`、`labels` 为有序五类数组、`thresholds` 为按模型名索引的对象。每个模型的值是按标签顺序排列的五个 tuned 数值。fixed 一律 0.50。 |
| `manifest.json` | 根键 `split="val"`、`sample_count=2146`、`labels`、`sha256`。最后一项是文件名到小写 64 位 SHA256 的映射。键为 `metrics.json`、`thresholds.json`，以及相对 artifacts/ 的十个模型文件名，如 `cnn/best.pt`。分隔符统一用 /。不含清单自身。 |

## 交审与冻结

复用 Python 3.12.x 和[三份依赖清单](../../04_技术开发规范/README.md)，不改共享版本。先检查环境，缺项再补。根目录运行 `python -m pip check` 和 `python -m pytest tests -q -rs`，uv 环境可用 `uv pip check`。Web 在 web/ 下运行 `npm test`、`npm run build`。保留现有 296 项 Python、16 项 Web 测试，新增测试按岗位页执行。缺环境、数据或交接文件时标待验，不凭模拟结果宣布完成。

负责人合并前在隔离副本核对三份提交。逐项确认后记录代码版本和清单哈希，锁定两套权重、标准化参数、配置和阈值。冻结前任何输入变动都要重新核对。未通过就保留待验状态。**正式测试留给 Day05。**

- [ ] A 的普通模型文件保持原样，加权模型可独立重载，两个目录没有混用。
- [ ] C 的 A1 与昨日结果一致，四组各有 10,730 次判断，同一模型切换规则后 AUROC、AUPRC 不变。
- [ ] B 的网页与 C 的三份 JSON 逐项一致，数据缺失时不显示模拟成绩。
- [ ] 对照表、命令、各提交号、校验值和未验项可追溯。按[协作指南](../../../CONTRIBUTING.md)提交。
