# C · 先用四道题检验评分程序

**今天先保证批卷没有算错。** 你可以完全离线做这件事，不等训练、不依赖网页。

## 现行指令

第一轮已通过。请打开 [第二轮 C 岗位任务书](Round02/C.md) 复制指令。

## 第一轮指令（已完成，仅供回看）

> 在 ECG-insight 项目中，先读 docs/03_DSH执行任务书/项目认知.md，再读 docs/03_DSH执行任务书/Day01/README.md 和同目录 C.md。只做 C 第一轮。检查 git status 和分支，先列文件、计算方法与验收办法，再动手。只改 C 的允许路径，交实测结果后停止。不要进入第二轮，不改样例或公共接口，不代替其他成员开发，不推送、合并或访问真实测试集。

## 工作边界

分支 `feat/evaluation`。只写 `src/metrics.py`、`tests/test_metrics.py`、`requirements/evaluation.txt`。临时输出放 `artifacts/evaluation/`。项目独立 Python 环境，NumPy、scikit-learn 和 pytest 即可。今天不建 API、不定正式阈值、不修改根目录依赖清单。

## 第一轮 · 手算 STTC，再用程序核对

1. 读同目录 [demo.json](demo.json)，确认 synthetic 为 true、列顺序固定、四个 ID 唯一。把 y 和 p 各排成 [4,5]。按记录 ID 关联，禁止借助行号匹配不同来源。
2. 实现 `score_labels(y, p, thresholds)`。输入 [N,5] 的二值真值、有限且在 [0,1] 的分数，以及五个有效门槛。按原始数值做 ≥ 判断。返回按标签名索引的字典，每项包含 `tp, fp, tn, fn, precision, recall, f1`。计数用整数，指标保留原精度，分母为零按 0 处理并注明约定。
3. 分开核对每条预测和整体计数。测试 0.50 等于门槛时也算选中，0.4999 显示成 0.50 仍不能选中。用临时副本改变一个分数检查输出随输入而变。覆盖错列数、非二值真值、越界分数和 NaN。
4. 运行 `python -m pytest tests/test_metrics.py -q`。交测试摘要、两行 STTC 实测值和手算过程，至少用一项断言独立对照 scikit-learn。不要调用待测函数生成期望值。

| STTC | TP | FP | TN | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed | 1 | 0 | 2 | 1 | 1 | 1/2 | 2/3 |
| example | 2 | 1 | 1 | 0 | 2/3 | 1 | 4/5 |

**到此停下。** 对照 B 的截图，demo-01 和 demo-02 的变化应当方向相反。没有截图也能单独交审。

## 第二轮 · 仅在第一轮审阅通过后执行

- 在同一函数添加 macro 和 micro 汇总。宏平均是五个标签对应指标的均值，微平均把 20 个判断展开。fixed 的微观计数按 TP、FP、TN、FN 为 (5,0,14,1)，example 为 (6,1,13,0)。检查每类计数相加为 4。
- 用连续分数计算各类、macro 和 micro 的 AUROC 与 AUPRC。AUPRC 用 precision_recall_curve 后对 recall、precision 进行梯形积分。只有单一真值时将不可定义的排序指标记录为 null 并说明原因，宏平均仅对有定义项求均值，标注有效类别数。测试切换门槛后排序指标不变。
- 补充全阴性、重复 ID、记录顺序打乱和微宏平均测试。复跑命令，列出哪些断言防止了哪种算错。只对照 A 的标签顺序和 B 的显示，不修改他们的分支。

**本人要能回答**　为什么门槛降低以后，召回率提高了，精确率却可能下降？
