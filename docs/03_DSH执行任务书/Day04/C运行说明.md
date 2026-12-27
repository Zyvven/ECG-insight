# Day04 C 运行说明 · 验证集四组对照与阈值清单

本说明只覆盖 Day04 的验证集比较：普通 CNN 与加权 CNN 在各自五个 tuned 门槛和
统一固定 0.50 门槛下的四组成绩。正式测试集仍封存，不读取 fold 10 波形。

## 输入与前置核对

- 项目独立 Python 3.12.x 环境，沿用三份锁文件清单：

```powershell
python -m pip install -r requirements/data.txt -r requirements/evaluation.txt -r requirements/training.txt
python -m pip check
python -m pytest tests -q -rs
```

- 官方两张表：`data/ptbxl_database.csv`、`data/scp_statements.csv`。
- 两个模型目录：`artifacts/cnn/` 与 `artifacts/cnn_weighted/`，每个目录必须
  同时存在 `best.pt`、`config.json`、`normalization.json`、`history.csv`、
  `val.csv` 五个文件。C 不读取权重内容，也不重新训练；权重和标准化参数文件
  用于哈希核对与配置一致性核对。
- 收到 A 的交接时先核对生成代码版本与十个文件的实际 SHA256。两套配置必须
  都满足 `run="full"`、对应 `model`、固定标签顺序、12 个导联、种子 42、
  12 轮、batch 64、`train_count=17084`、`val_count=2146`；同一架构、学习率、
  划分、标签和导联顺序；两套标准化参数一致。加权版还必须提供
  `train_positive_counts` 与 `pos_weight`，与官方 fold 1–8 的 17,084 条训练
  标签统计一致，浮点权重相对误差不超过 `1e-6`。
- 两份 `val.csv` 都按 `ecg_id` 与官方 fold 9 的 2,146 条有效记录独立对齐，
  逐位核对五列真值；拒绝错号、重复、缺行、多行、非二值真值、NaN/Inf、越界
  分数及 8 行试跑表。打乱预测行序不影响数值结果。

## 运行命令

```powershell
python -m pip check
python -m pytest tests -q -rs
python evaluate.py --split val --compare --data-root data --artifacts-root artifacts
Get-FileHash -Algorithm SHA256 artifacts/day04/metrics.json,artifacts/day04/thresholds.json,artifacts/day04/manifest.json
```

`--compare` 只接受 `--split val`，拒绝与 `--smoke`、`--model`、`--predictions`
和单文件输出混用。已有单模型完整命令与 `--smoke` 行为保持不变。

## 阈值与四组结果

- 每个模型、每个标签只在整数 `k=1…99` 的 `k/100` 候选中搜索，最大化
  `F1 = 2TP/(2TP+FP+FN)`；分母为零沿用现有评分约定记 0。分数使用原始值做
  `p >= 门槛` 判断，不提前四舍五入。
- 并列时先取 `|k-50|` 最小，再取 `k` 较大者。例如 `0.49` 与 `0.51` 并列
  取 `0.51`。两个模型各自搜索，不借用对方门槛。
- 四组固定编号：A1 为普通版 fixed，A2 为普通版 tuned，B1 为加权版 fixed，
  B2 为加权版 tuned。每组都含五类与 macro、micro 的完整指标及四格计数；
  每类四格之和为 2,146，micro 为 10,730。同一模型切换门槛时 AUROC、AUPRC
  不变。

## 输出文件

成功时在 `artifacts/day04/` 原子写出四份文件（清单最后发布）：

- `metrics.json`：`val → cnn / cnn_weighted → fixed / tuned → 五类及 macro、micro`，
  叶子指标小写，每类与 micro 保留整数 `tp, fp, tn, fn`。
- `thresholds.json`：`split="val"`、有序 `labels`、`thresholds` 按模型名保存
  五个 tuned 数值；fixed 使用统一 0.50。
- `manifest.json`：`split="val"`、`sample_count=2146`、`labels` 与 `sha256`；
  哈希键为 `metrics.json`、`thresholds.json` 及相对 `artifacts/` 的十个模型
  文件名（如 `cnn/best.pt`，分隔符 `/`），不含清单自身。哈希按写盘后的实际
  字节计算。
- `comparison.md`：本地汇总，写明验证集、两套门槛、四组总体 macro/micro 指标、
  五类 FN/FP、HYP 与 MI 的数量与漏报比例、三类净变化（A2−A1、B2−B1、B1−A1）
  及解释；只含汇总，不含逐条编号或分数。

任何输入校验、配置/历史/最佳轮核对、写入或替换失败都不会留下冒充成功的完整
结果；替换后续文件失败时回滚本次已发布的整个文件组，若回滚也失败则保留备份
并在错误信息中列出受影响文件和备份路径。失败时 A 的输入文件和旧输出保持原样，
且不覆盖 Day03 的 `artifacts/cnn/` 产物。

## 本地验证范围与待验

自动化测试覆盖：阈值等于分数、反向调高、0.49/0.51 并列、搜索返回 0.51、
调高后的正例/负例边界、乱序预测、两套配置互换、权重列错/缺失、配置架构与
学习率不一致、标准化参数不一致、缺文件、核对期间输入哈希变化、第二个/最后
输出被占用、首次写入失败、失败回滚与回滚受阻保留备份、三份 JSON 可重新读回
及 manifest 与写盘字节哈希一致。真实性能与 A1 与 Day03 基准的对照只有在
官方数据和两套交接包齐全后复跑通过才算验证；缺少交接包时标「真实联调待验」，
不能用合成数据或单套普通模型冒充四组结果。

## 本人能讲清

**为什么在选门槛用过的同一批题上提高 F1，仍需要独立测试集才能说明效果？**
因为门槛是在验证集上按 F1 最大挑出来的，同一批题既用来挑参数又用来报成绩，
成绩会偏乐观（过拟合验证集的选择）；只有未参与选门槛/选模型的独立测试集上
复现，才能说明这种改法对未见数据是否真的有效。

## 复核补充

四组比较要求两份配置各自具有网络架构 `architecture`、有限且大于零的学习率 `lr`、分别说明训练与验证数据的 `selection.train` 与 `selection.val`。即使两边同时缺失相同字段也停止比较，返回非零并保留上次四份输出。若另有 `split` 字段，两套配置也须一致。

联合复核使用两套真实交接包和官方 CSV。修复后重新运行对照命令，四组各 10,730 次判断，A1 与 Day03 基准一致。生成的三份 JSON 和比较摘要均与修复前逐字节相同。
