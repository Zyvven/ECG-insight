# Day03 · 12 月 26 日｜训练第一个完整模型

**今天要回答一个问题。** 同一张验证集心电图，在 A 的预测表、B 的网页和 C 的评分程序里，能否得到相同的五个分数和判断？

昨天只用 32 条训练、8 条验证，证明程序能跑。今天用全部有效训练记录训练普通一维 CNN，用完整验证集检查表现。正式测试集仍封存。

| 岗位 | 现在就能做 | 当天验收 |
|---|---|---|
| [A · 数据与训练](A.md) | 补齐 100 Hz 文件，准备训练与保存流程 | 17,084 条训练，2,146 条验证，交可重载的最佳权重和验证表 |
| [B · Web 与推理](B.md) | 用昨日试跑权重接通“开始分析” | 浏览器现场计算两条验证记录的分数，与 A 逐项核对 |
| [C · 评估与整合](C.md) | 用模拟题和昨日验证表验证程序 | 独立核对全部验证记录，输出固定 0.50 的五类及宏微指标 |

> **下载等待提醒**　昨天 A、B 都遇到过下载阻塞，B 的一个 wheel 耗时约 20 分钟。今天先查缓存和现有环境。30 秒检查进度，连续 60 秒无进展就由 DSH 主动提醒本人。单个依赖预计或实际达到 3 分钟时也要告知，能继续的工作先做。详见[下载等待约定](../DSH通用执行规范.md#下载卡住要主动提醒)。

## 先换分支，再复制岗位指令

第二天的三个 PR 已合并。**继续用原项目文件夹，不重新下载整个仓库。** 在项目根目录用 PowerShell 逐行执行。看见改动、报错或不认识的远端就停下保留现场，别重置、删文件或强推。

```powershell
git status -sb
git remote -v
git fetch origin
git switch main
git pull --ff-only origin main
git status -sb
```

确认工作区干净，仓库为 `Zyvven/ECG-insight`，本地 main 与 origin/main 一致，能看到本文件。**下面只执行自己那一行。** 已建过今天的分支就切回原分支，不重复创建。接着打开岗位页，复制开头的指令给 DSH。

| 岗位 | 首次建立今天的分支 | 推送后开新 PR |
|---|---|---|
| A | `git switch -c feat/day03-training` | [A 提交入口](https://github.com/Zyvven/ECG-insight/compare/main...feat/day03-training?expand=1) |
| B | `git switch -c feat/day03-web` | [B 提交入口](https://github.com/Zyvven/ECG-insight/compare/main...feat/day03-web?expand=1) |
| C | `git switch -c feat/day03-evaluation` | [C 提交入口](https://github.com/Zyvven/ECG-insight/compare/main...feat/day03-evaluation?expand=1) |

## 怎么配合，避免等人

- **A 优先准备数据。** [官方文件](https://physionet.org/content/ptb-xl/1.0.3/)按 `filename_lr` 取。沿用两张 CSV，先验证全表患者划分，再对有效记录按数值型 `ecg_id` 排序。fold 1–8 训练，9 验证。A 只需补齐这两组共 **19,230 对**文件。B 需要两张表和有效验证集前两条波形。C 只要两张表。已有文件复用。
- **B、C 不用等训练结束。** A 本人可先私下交接昨日的试跑包，B 取 `artifacts/day02/cnn/` 下的 `smoke.pt`、`config.json`、`normalization.json` 和 `val.csv`，C 只取表。B 用昨天 8 条验证中的前两条，按同一规则也是今天完整验证集的前两条。暂时拿不到文件就用人工输入做单元测试，真实联调单独标待验。
- **正式交接。** A 自检通过后，由本人把下表指定文件私下交给 B 和 C，附生成版本和各文件 SHA256。接收方用 `Get-FileHash` 核对，保存到相同相对目录。包有变动就按同一版本整套更新并复测。各人只交自己的代码和可公开的汇总证据。
- **只验收一次。** 按[通用执行规范](../DSH通用执行规范.md)连续做，有问题及时提醒本人。完成后本人检查并按[协作指南](../../../CONTRIBUTING.md)提交当天 PR，返工沿用它。无需群内日报。不要抢先合并同伴分支。

## 三个人约定的输入输出

今天统一使用 Day02 的 CNN 结构、种子 42、12 轮、每批 64 条、Adam 学习率 0.001。后续加权训练沿用这套预算，方便比较。轮次、批量与种子写进配置，记录实际设备和线程数。

正式普通模型目录为 `artifacts/cnn/`。试跑继续使用 `artifacts/day02/cnn/`，两处不得混用。以下文件都留本地，按需交接。

| 文件 | 谁写、谁用 | 必须能核对什么 |
|---|---|---|
| `best.pt` | A → B | 现有 `build_model()` 可严格加载的 state_dict |
| `config.json` | A → B、C | `run="full"`、`model="cnn"`、`labels`、`leads`、`seed`、`epochs`、`batch_size`、`best_epoch`、`best_macro_auroc`、`train_count`、`val_count` 以及复现实验所需配置 |
| `normalization.json` | A → B | 沿用 `leads, mean, std, std_floor`，只从 17,084 条训练记录拟合 |
| `val.csv` | A → B、C | 2,146 行数据，原始精度。B 仅用于离线核对，网页推理不读这份表 |
| `history.csv` | A → C | 每轮一行，`epoch,train_loss,val_loss,val_macro_auroc`，轮次从 1 开始 |
| `metrics.json` | C → 负责人 | `val → cnn → fixed → 类别或 macro、micro`，本日只算固定阈值 |

`val.csv` 表头与昨天相同，UTF-8、逗号分隔，无额外索引列。

```text
ecg_id,y_NORM,y_MI,y_STTC,y_CD,y_HYP,p_NORM,p_MI,p_STTC,p_CD,p_HYP
```

单条波形为原始 mV、float32、`[12,1000]`。五列依次为 `NORM, MI, STTC, CD, HYP`。分数为五个 sigmoid 输出。比较原值 `p >= 0.50`，显示时再格式化。统一对照验证集按编号升序前两条。不得上传逐条分数、波形、权重或真实截图。

## 环境与最终复核

从项目根目录使用 Python 3.12.x 独立环境，复用三份清单。先在当前环境检查依赖版本与可用性，已满足三份清单就跳过安装，直接做检查和测试。以下为已经联测的 CPU 方式。B 的前端仍用 Node 24 与已有锁文件。各岗位新增入口见个人页，现有 `--smoke` 必须继续可用。

```powershell
python -m pip install -r requirements/data.txt -r requirements/evaluation.txt -r requirements/training.txt
python -m pip check
python -m pytest tests -q -rs
```

负责人在隔离副本复测三份提交。验收看真实证据，不设最低分数线。

- [ ] 保留 Day02 已通过的 Python 161 项、Web 14 项并补新测试。记录通过、失败、跳过数及原因。
- [ ] A 重载后导出的 2,146 行通过 C 的独立核对。C 得到 10,730 次判断，宏 AUROC 与 A 选中轮次一致。
- [ ] B 真实推理两条共 10 个分数，报告与 A 的最大绝对差和判定差异数。分差上限 `1e-5`，判定不一致须查明，不通过修改门槛消除差异。
- [ ] 下载或训练尚未完成就如实标待验，保留可续做的成果。小样本演示不能替代完整验收。今天不训练加权模型、不搜索阈值、不做测试集推理。
