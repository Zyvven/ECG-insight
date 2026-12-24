# C · 把逐项批改扩展成整套成绩单

第一轮 19 项测试通过，依赖修复已在 [f6fbc29](https://github.com/Zyvven/ECG-insight/commit/f6fbc2931326d95cfead76ad63aa74469c47c009) 复核。第二轮要保证每一列、两个平均值以及网页显示都能互相对得上。

**版本检查**　若本地仍是 e411998，先确认位于 feat/evaluation 且工作区干净，执行 `git pull --ff-only origin feat/evaluation`。如果有未提交工作或无法快进，保留现场再协调。已包含 f6fbc29 的工作区不必重复拉取。

## 直接复制给 DSH

```text
我负责 C，第一轮已通过。只执行 Day01 第二轮，工作分支 feat/evaluation，应包含提交 f6fbc29。
先在项目根目录检查 git status -sb、git remote -v、git log -1 --oneline。保留已有改动。执行以下只读同步和阅读命令：
git fetch origin main
git show "origin/main:docs/03_DSH执行任务书/项目认知.md"
git show "origin/main:docs/03_DSH执行任务书/Day01/Round02/README.md"
git show "origin/main:docs/03_DSH执行任务书/Day01/Round02/C.md"
如读取失败或分支不对，报告原因，别切换、重置或合并。读到第二轮的完整文件后，不要重复执行文件里的开工指令。先列允许改动的文件、验证方法和停止点，再按任务书实施。沿用修复后的依赖。仅修改 src/metrics.py、tests/test_metrics.py，完成宏微平均、排序指标和异常输入测试。
仅本地开发。提交实际测试命令、结果和未测项后停止，等本人检查。不自行 commit、push、合并，不进入 Day02。
```

## 先保护第一轮结果

沿用 `requirements/evaluation.txt`。不改 A、B 的代码、参考题或依赖。只读 [demo.json](../demo.json)，不得使用真实测试集。保留 `score_labels(y, p, thresholds)` 和逐类的原有七个字段。首轮测试中“恰好只有五个键或七个字段”的断言需按新接口扩展；不删除原来的数值、类型与边界断言。

## 本轮实现

1. **输入核验。** 继续要求 [N,5]、五个门槛、二值真值和有限的 0–1 分数。N=0 时明确报错。为按编号对齐的输入提供独立辅助函数，接收分别含 ID 的真值与预测记录，返回对齐后的 ID、y、p。先校验空 ID、重复 ID、两侧 ID 集合不一致，再构建字典。禁止用覆盖记录、取交集或截断来悄悄修补。原评分函数只有数组，不能让它猜 ID。
2. **逐类和总体。** 返回五个标签后追加 `macro`、`micro`。逐类保留 tp、fp、tn、fn、precision、recall、f1，新增 auroc、auprc。macro 为逐项平均，含 precision、recall、f1、auroc、auprc 和 `valid_ranking_labels` 有效排序类别数。micro 展平全部判断重算五项指标，保留四个合计计数。宏 F1 是五个 F1 的平均值。
3. **曲线面积。** 用连续分数计算 AUROC。AUPRC 用 `precision, recall, _ = precision_recall_curve(...)` 后 `auc(recall, precision)`。按召回率方向正确做梯形积分，不使用 AP 代替，不输入门槛化后的 0/1 预测。只有一个真值类别时两个排序指标都记为 Python None，导出为 JSON null；说明原因。两个宏排序指标仅平均有定义的类别，全部无定义时为 None。micro 单独在展平后判断是否可计算。Precision、Recall、F1 沿用零除记 0 的约定。
4. **可交接结果。** 原始指标不提前舍入，计数与浮点使用 Python 原生类型。结果须能用 `json.dumps(result, allow_nan=False)` 导出。临时输出仅放 `artifacts/evaluation/`，真实的多模型评估脚本和正式阈值搜索留到后续。

## 手算核对表

四行五列共有 20 个判断。下面是本轮的模拟题预期值，不是模型成绩。分数比较允许浮点误差。

| 规则 | micro 的 TP / FP / TN / FN | micro F1 | macro F1 | STTC F1 |
|---|---|---:|---:|---:|
| fixed | 5 / 0 / 14 / 1 | 10/11 | 14/15 | 2/3 |
| example | 6 / 1 / 13 / 0 | 12/13 | 24/25 | 4/5 |

两套规则的 STTC AUROC 均为 **0.875**，梯形 AUPRC 均为 **11/12**，有效排序类别数为 5。若得到其他值，先检查是不是把平均精确率 AP 当成面积，或误用了离散预测。

## 测完再交

- [ ] 每类四个计数之和为 4，micro 四个计数之和为 20。改变门槛后所有 AUROC、AUPRC 不变。
- [ ] 全阴性、全阳性、仅个别类别缺阳性、空批次、无预测阳性和相同分数并列均有覆盖。
- [ ] 两侧记录分别打乱再对齐，成绩保持一致。两侧分别制造重复和缺失 ID 时均明确失败。
- [ ] 0.50 等于门槛仍勾选，0.4999 仍不勾选。临时改 demo-01 的 STTC 为 0.34，示例 F1 降至 0.500。
- [ ] 与 B 对照 STTC 两行计数和 F1。B 尚未交审时先交独立结果，跨模块核对标为待验，不能声称已联调。

执行 `python -m pytest tests/test_metrics.py -q -rs`，再用 `python -m pip check` 或 `uv pip check` 核对依赖。交指标表、有效类别数、测试摘要、未验证项。说明为什么改了门槛会改变 F1，却不会改变 AUROC。
