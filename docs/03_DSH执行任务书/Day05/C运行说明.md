# Day05 C 运行说明 · 正式测试评分、图表与报告初稿

本说明覆盖 Day05 的正式测试路径：用官方两张表独立构造 fold 10 的 **2,158** 条有效
参考，核对 Day04 冻结清单与 A 的 `artifacts/day05/inference/`，按冻结门槛一次算出
四组成绩。不重新训练、不重选门槛、不读取测试波形，不做测试集调参。

## 环境与输入

- 项目独立 Python 3.12.x 环境，复用 `requirements/data.txt` 与
  `requirements/evaluation.txt`；正式评分路径不导入 torch，不需要下载测试波形。
  完整 Python 测试需要三份清单（含 `requirements/training.txt`）；缺 torch 时先跑
  评估相关测试并把全套测试标待验。画图优先使用已有 matplotlib 环境，Word 初稿
  使用独立文档环境（python-docx），不把文档依赖加入共享清单。

```powershell
python -m pip check
python -m pytest tests -q -rs
python evaluate.py --split test --data-root data --artifacts-root artifacts
Get-FileHash -Algorithm SHA256 artifacts/day05/results/metrics.json,artifacts/day05/results/manifest.json
```

- 官方表：`data/ptbxl_database.csv`、`data/scp_statements.csv`。
- 冻结包：`artifacts/day04/manifest.json` 的固定 SHA256 为
  `d0b1209766b48b18ec10eb3bacc8a516e4309a5af52e3fb1e2add0daa74f50a7`。程序先核对
  该固定值，再核对清单 12 项（`metrics.json`、`thresholds.json` 及两个模型目录各
  五个文件）的实际字节哈希；评分完成后再核对一遍，任何变化都失败。
- A 的测试包：`artifacts/day05/inference/` 下 `cnn.csv`、`cnn_weighted.csv`、
  `inference.json`。两表各 2,158 行、UTF-8、逗号分隔、11 列固定表头；
  `inference.json` 含 `split="test"`、`sample_count=2158`、`labels`、
  `freeze_sha256`、两表 `sha256`、两模型 `best.pt` 的 `model_sha256`。程序核对
  字段、文件哈希、模型对应，不接受验证集表或只互相一致的错误两表。

## 正式测试路径与输出

`evaluate.py --split test` 只接受 `--data-root` 与 `--artifacts-root`；拒绝与
`--smoke`、`--compare`、`--model`、`--predictions` 和单文件输出混用。旧验证、
对照和试跑命令保持不变，旧的 `--split test --compare` 继续拒绝。

- 独立参考：`build_full_reference(data_root, fold=10, expected_count=2158)`；
  严格沿用 `align_predictions`，按 `ecg_id` 对齐并逐位核对五列真值，拒绝错号、
  重复、缺行、表头/标签错序、非二值真值与非法分数。
- 门槛：固定 `0.50` 与 Day04 `thresholds.json` 中两个模型的五个 tuned 值；不调用
  阈值搜索，不写回 Day04 或验证产物。每类四格之和、micro 四格之和与五类合计
  逐项核对；同一模型切换门槛后 AUROC/AUPRC 必须不变。
- 成功时在 `artifacts/day05/results/` 成套原子写出：`metrics.json`
  （`test → cnn / cnn_weighted → fixed / tuned → 五类及 macro、micro`）、
  `comparison.md`（一行一组四组 FN/FP/Macro-F1/Macro-Recall，另附每组七行完整表）
  和 `manifest.json`（`split="test"`、`sample_count=2158`、`labels`、
  `freeze_sha256`、`sha256` 仅含 `metrics.json` 与原 `thresholds.json`、
  `inference_sha256`）。清单最后发布，哈希按写盘后实际字节计算。
- 失败时整组回滚，不覆盖旧输出与 A 的输入，不留下冒充成功的临时结果；回滚受阻
  保留备份并提示路径。C 只把 `metrics.json` 和 `manifest.json` 私下交 B，不把
  逐条预测、错误编号或原始波形放进网页包或公开仓库。

## 图表、案例与报告

正式结果生成后可运行（使用已有 matplotlib 环境）：

```powershell
python plot_results.py --data-root data --artifacts-root artifacts
```

它从 `artifacts/day05/results/metrics.json` 生成 A2 五类 2×2 混淆矩阵（行真值、
列预测，顺序为阴性、阳性）和四组 Macro-F1/FN/FP 对照图，输出到
`artifacts/day05/materials/C/figures/`；并从 A2 预测表按五类顺序轮取至少 5 条
不同编号、兼顾 FN/FP 的错误案例，写到本地 `artifacts/day05/results/error_cases.json`
（不入网页包/公开清单）。报告初稿位于
`artifacts/day05/materials/C/01_实验报告_初稿.docx`，真实验收后再用实际测试数字、
图表与错误案例替换待填表格。

## 本地验证范围与待验

自动测试覆盖：小数组手算 TP/FP/TN/FN 与门槛等号、测试参考精确 2,158 与错误条数、
固定门槛不搜索、乱序预测结果不变、冻结清单与推理清单哈希/模型对应校验、缺文件/
错号/重复/缺行/非二值/NaN/越界、旧清单配新文件、写入失败与整组回滚、manifest
哈希与写盘字节一致、错误案例轮取与补齐。真实测试成绩、图表、真实错误案例和 Word
初稿待 A 交 `artifacts/day05/inference/` 后生成；缺包时标「正式测试联调待验」，
不能用验证分数推算测试数字。全套 `pytest tests` 需训练依赖（torch）环境补跑。

## 本人能讲清

- **测试 F1 低于验证 F1，为什么必须如实报告？** 测试集没有参与选模和选门槛，
  才是独立泛化检查；低就说明方案泛化不好，看到成绩后改门槛或换轮次会破坏独立性。
- **为什么减少漏报可能增加误报？** 降低门槛或更偏向阳性会让更多样本被判为阳性，
  抓到更多阳性（漏报减少）的同时也会把更多阴性误报为阳性（FP 增加）。
