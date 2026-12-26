# A · 让模型在训练时更重视少见标签

昨天模型遇到 HYP 的机会比 NORM 少。今天用同样的数据、网络和训练轮数，只调整阳性样本的损失。训练时给每类阳性样本的损失乘一个系数。检查这样做能否减少漏报。没有改善也保留这次实验。

## 复制给 DSH

本人按[总览](README.md)切到当天分支后，把以下整段发给项目根目录下的 DSH。

```text
我负责 A，只做 Day04。先检查 git status -sb、git remote -v、git log -1 --oneline 和 git merge-base --is-ancestor a31e3c7 HEAD 的退出码。仓库应为 Zyvven/ECG-insight，分支 feat/day04-training，包含 Day03 合并和 Day04 文档。异常或有不明改动先只读检查并告诉我，保留现场。
依次读 docs/03_DSH执行任务书/项目认知.md、docs/03_DSH执行任务书/DSH通用执行规范.md、docs/04_技术开发规范/README.md、docs/03_DSH执行任务书/Day04/README.md 和 docs/03_DSH执行任务书/Day04/A.md。只做本岗位范围，不递归执行开工指令。
复用昨天的训练数据和普通 CNN，只开发 cnn_weighted。在本页列出的条件满足、本人同意本次完整训练后运行一次 12 轮加权训练并单独重载。不要重训普通模型，不调门槛，不把普通版权重当初始化。
先查环境和缓存。有下载每 30 秒核对实际进度，连续 60 秒没进展，或单个依赖预计或实际达到 3 分钟，立即在本会话告诉我。遇到拿不到交接包、反复失败或需改共用约定，及时说清影响、已试办法和需要的帮助，继续能独立做的事。不要重复空等。
连续工作到当天自测结束。给我实际命令、修改文件、通过/失败/跳过数、待验项、交接清单和一句通俗解释。不要动 fold 10 波形、覆盖旧成果、提交推送、合并或外发，未经本人明确授权不做额外训练。不要进入 Day05。
```


## 修改范围与输入

只改 `train.py`、`src/training.py`、`tests/test_full_training.py`、可新增 `tests/test_weighted_training.py` 和 `Day04/A运行说明.md`。不改网络、数据划分、依赖、C 的评分模块或 Web。保留 `cnn`、`--smoke`、`--reload-only` 的已有行为。拒绝不支持的参数组合。

- 用昨天的两张 CSV 和 19,230 对 100 Hz 文件。先检查文件和患者划分，缺失只补缺项。训练前后核对 [Day03 普通模型五个文件](../Day03/A运行说明.md)的 SHA256。过去的训练文件和 `artifacts/day02/` 只读。
- 只从 fold 1–8 的 17,084 条有效记录，按列统计阳性数 P。每类 `pos_weight = (17084 - P) / P`，用实际训练集行数和标签算出。训练前检查二值标签、正负例都存在、权重有限且为正。异常停下查数据。

| 类别 | 训练集阳性数，供复查 | 权重约值 |
|---|---:|---:|
| NORM | 7,596 | 1.2491 |
| MI | 4,379 | 2.9013 |
| STTC | 4,186 | 3.0812 |
| CD | 3,907 | 3.3727 |
| HYP | 2,119 | 7.0623 |

以上由官方两张表独立计算。禁止从表中抄数用于训练。权重用于 `BCEWithLogitsLoss(pos_weight=...)`，与 logits 同设备、同浮点类型。验证损失沿用未加权 BCE，便于横向比较。加权和普通训练损失的数值不能直接比较。

## 实验只改变损失函数

1. 复用原一维 CNN、初始化和打乱顺序。种子 42，第 k 轮打乱用 42+k−1，batch 64，保留尾批，Adam 学习率 0.001，12 轮，不加增强或重采样。优先沿用昨天同一台 CPU、8 线程环境。只用训练集逐导联拟合标准化，核对与普通版一致。
2. 每轮在全部 2,146 条验证记录上以 eval 模式、关闭梯度、一次 sigmoid 得分。选未舍入 Macro-AUROC 最大的轮次，完全并列选早者。保存独立最佳参数。不挑种子、不追分追加训练。
3. 默认写入 `artifacts/cnn_weighted/`。拒绝误用普通版目录及错配配置。目录已有任一成果，包括中断残留或重载前验证表，就保留并提醒本人，不能自动追加 `--overwrite`。重载只读最佳权重，不重新训练。
4. 沿用 Day03 五文件及表头。配置中 `model="cnn_weighted"`、`run="full"`，保留原有字段，新增 `train_positive_counts` 和 `pos_weight` 两个五元素数组，依固定标签顺序。记录训练与验证损失口径、环境、线程、数据版本和耗时。重载验证配置、标签、导联、权重及维度，错配即报错。

## 期望交付的命令与验收

先跑单元测试，再按需执行下面两条新命令。若已有本次训练结果，先核对来源，只运行能安全续做的步骤。

```powershell
python -m pytest tests/test_full_training.py -q
python train.py --model cnn_weighted --data-root data
python train.py --model cnn_weighted --data-root data --reload-only
Get-FileHash -Algorithm SHA256 artifacts/cnn_weighted/best.pt,artifacts/cnn_weighted/config.json,artifacts/cnn_weighted/normalization.json,artifacts/cnn_weighted/history.csv,artifacts/cnn_weighted/val.csv
```

- 用人工数组测试 4 条中 1 个正例时权重为 3、无正例或无负例拒绝、只加权阳性损失、改验证标签不影响权重。另测目录冲突、部分产物保护、普通版回归、错模型重载拒绝。自动测试不用真实文件、不开完整训练。
- 新进程重载后按编号核对 2,146 × 5 个分数。最大绝对差 ≤ 1e-5，固定 0.50 判定差异为 0。异常不发布新验证表。不得调门槛消除差异。
- PR 写清实际五个权重、最佳轮、验证 Macro-AUROC、耗时、重载误差、判定差异和测试情况。按[总览交接](README.md)给 C 及负责人。对照实物清点文件，不遗漏配置。

**自己能讲清楚**　为什么 HYP 的 7.06 是训练时的损失权重，不能乘到网页分数上？
