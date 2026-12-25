# C · 独立批改完整验证集

昨天只核对了 8 张心电图，今天要核对 2,146 张。每张有 5 项判断，合计 10,730 项。先确认题号和参考答案都正确，再判断模型漏报和误报了多少。

## 复制给 DSH

按[总览](README.md)建好分支后，在仓库根目录打开 DSH，复制以下整段。

```text
我负责 C，只做 Day03。先检查 git status -sb、git remote -v、git log -1 --oneline 和 git merge-base --is-ancestor 1123a2c HEAD 的退出码。应在 Zyvven/ECG-insight 的 feat/day03-evaluation，已包含 Day02 合并和本日文档。若分支不符、基线缺失或有来源不明的改动，先只读检查并告诉我，不要重置或覆盖。
依次读 docs/03_DSH执行任务书/项目认知.md、docs/03_DSH执行任务书/DSH通用执行规范.md、docs/04_技术开发规范/README.md、docs/03_DSH执行任务书/Day03/README.md 和 docs/03_DSH执行任务书/Day03/C.md。不递归执行文档中的开工指令。
保留 Day02 --smoke，独立核对全部有效 fold 9 记录、固定 0.50 的成绩与 A 的最佳轮次。只读 A 的产物，不动模型、不调阈值、不做正式测试。
下载时请注意，先查现有环境和缓存。训练依赖下载受阻时，可用已有评估环境先跑读表与评分测试，全套测试标待验。启动后 30 秒检查进度，连续 60 秒无进展立即在当前会话告诉我，不重复空等。单个依赖预计或实际达到 3 分钟也要主动提醒，有进度可后台继续。
按天连续开发并自测，不设固定汇报。没有可行办法、重试无进展或公共约定冲突时立即在当前会话说明卡点、影响、尝试和需要的帮助，其他独立工作继续。交出实际命令与证据、失败或跳过项和一句我能讲懂的解释。未跑通的写待验。未经本人授权不提交、不推送、不合并、不外发。不要读取 fold 10 波形或进入 Day04。
```

## 改动范围

`evaluate.py`、`src/evaluation.py`、`tests/test_evaluation.py`、`tests/test_full_evaluation.py`、`docs/03_DSH执行任务书/Day03/C运行说明.md`。复用 `src/data.py` 和 `src/metrics.py`，不改它们、A 的代码、B 的页面或依赖。不需要下载验证波形，不要求提前合并同伴分支。

## 先独立拿到答案

1. 用[官方两张 CSV](https://physionet.org/content/ptb-xl/1.0.3/)和本仓库现有函数验证患者划分、构造标签、排除全零。取全部有效 fold 9，按数值编号升序，必须正好 2,146 条。先取完整集合，再检查条数。保留试跑默认的前 8 条行为，正式模式不要沿用 `limit=8` 或截取前 2,146 条掩盖数量异常。
2. 复用昨日严格读表和 `align_records`。先查 11 列表头、编号唯一、两侧编号集合相等、五位真值与独立答案一致、分数有限且处于 0–1。不能根据 A 的文件挑选参考记录。完整模式不能接受 8 行试跑表，反过来也要拒绝。
3. A 尚未交表时，用 [Day01 四题](../Day01/demo.json) 在临时目录复测。固定阈值 micro 的 TP、FP、TN、FN 应为 5、0、14、1，micro F1 为 10/11、macro F1 为 14/15，STTC 的 AUROC 为 0.875、梯形 AUPRC 为 11/12。另用人工小表测试完整分支及异常处理。不要把这些数当作完整训练结果。

## 拿到正式表以后

- 按[总览](README.md)核对 `config.json`、`history.csv`、`val.csv` 的生成版本与 SHA256。检查 `run=full`、`model=cnn`、五列顺序和训练、验证数量。全量命令从指定预测表的同目录读取配套配置和历史。不要读取权重、重新训练或改写 A 的文件。
- 固定五个门槛均为 `0.50`，复用 `score_labels`，逐类及 macro、micro 输出 AUROC、梯形 AUPRC、Precision、Recall、F1。每类与 micro 同时保留 TP、FP、TN、FN。检查每类四项之和为 2,146，micro 为 10,730。macro F1 取五类 F1 的平均。检查有效排序类别数应为 5，有异常先查数据，不能填零冒充有效值。
- 对 `history.csv` 逐轮核对轮次连续、指标有限、预算与配置一致。取未舍入验证 macro AUROC 最高轮，完全并列取最早。应与 `best_epoch` 一致。对比该轮历史值、`best_macro_auroc` 和从预测表复算的值。最大绝对差超过 `1e-6` 时先查模型版本、排序和导出精度，报告差值，先不发布结果。
- 按 `val → cnn → fixed → 标签名或 macro、micro` 原子写 `artifacts/cnn/metrics.json`，用 `allow_nan=False`。再从同一份结果生成便于组员阅读的本地 `artifacts/cnn/validation_summary.md`。标明“验证集 · 普通 CNN · 固定 0.50”，附样本数、七行指标、各类漏报和误报数。注明哪一类召回率最低，区分漏报数量与漏报比例。不要写个体记录，更不能据此宣称临床有效。
- 对临时副本打乱行序、替换一个编号、改动一个标签、删除一行、重复一行、注入 0.8 的真值或非有限分数，另测错配的最佳轮次。乱序后指标应相同，其余都要报错且不能覆盖已有结果。复查原文件哈希不变。

## 命令和交审

前一条评分命令回归昨天试跑，后一条由今天新增。两条都必须显式指定验证集和预测表，拒绝 `--split test`。

```powershell
python -m pip check
python -m pytest tests -q -rs
python evaluate.py --smoke --split val --model cnn --data-root data --predictions artifacts/day02/cnn/val.csv
Get-FileHash artifacts/cnn/config.json,artifacts/cnn/history.csv,artifacts/cnn/val.csv -Algorithm SHA256
python evaluate.py --split val --model cnn --data-root data --predictions artifacts/cnn/val.csv
```

PR 写清使用的 A 版本、测试结果、2,146 行和 10,730 次判断核对、有效类别数、最佳轮次与复算差值。只公布汇总，不贴逐行内容或私下链接。真实性能尚未验证时标“完整验证集联调待验”。到此停止，阈值搜索与加权对照留到下一天。

**本人能解释**　为什么显示两位小数前就要作判断？为什么验证集上最好的成绩还不能当成最终测试成绩？
