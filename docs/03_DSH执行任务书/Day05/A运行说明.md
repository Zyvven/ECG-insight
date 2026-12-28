# Day05 A 运行说明 · 冻结模型正式测试推理

**用途**：核验 Day04 冻结方案后，用已冻结的普通模型 `cnn` 与加权模型 `cnn_weighted` 对官方 fold 10 的 2,158 条有效测试记录各做一次完整推理，导出两张预测表与来源清单，先私下交 C；再补数据统计、训练曲线与方法文字等报告素材。
**分支**：`feat/day05-inference`（基于 main `3037a74`，含 `f352967` 的 Day04 冻结记录与 Day05 文档）。
**范围**：只做冻结模型推理、测试文件准备与报告素材；不重训、不重选轮次、不重新拟合标准化、不调阈值、不改网页或评估代码、不读测试成绩做选择。

## 一、环境与数据

- 复用 Day04 环境（未改依赖）：Windows x64、Python 3.12.10、torch 2.16.0+cpu、numpy 2.5.5、pandas 3.1.2、wfdb 6.3.0、scikit-learn 1.9.0、pytest 9.2.0；CPU 8 线程，batch 64。
- 测试波形：用两张官方 CSV 校验编号唯一与患者不跨集合后，取 fold 10 且至少一个诊断超类阳性的 **2,158 条**记录（`split_ids(...)["test"]`，按数值编号升序），按 `filename_lr` 只补取 100 Hz 的 `.hea`/`.dat`，不重下已有数据、不取 500 Hz、不混入训练/验证记录。
- `fetch_data.py` 新增显式 `--split test`（保留不带该参数时的原行为）；校验改为同时检查训练/验证/测试三个集合的有效条数（17084/2146/2158）与两两患者交集。

```powershell
python fetch_data.py --split test --data-root data --manifest artifacts/data/day05_test.json                  # 只列缺失，不联网
python fetch_data.py --split test --data-root data --manifest artifacts/data/day05_test.json --download --workers 4
```

本次实测：补齐 2,158 条记录（4,316 个文件），**0 失败**，耗时 187 秒；`artifacts/data/day05_test.json` 显示 2158/2158 就绪。本机 `data/records100` 现共 21,388 对 100 Hz 文件。

## 二、冻结清单核验（只读，绝不重新生成清单）

`Day05_A_freeze.zip` SHA256 = `648197b4ea05ced783fe4daf446ebc4645ef91fd41880858fe903216c091f169`，解压后 `artifacts/day04/manifest.json` SHA256 = `d0b1209766b48b18ec10eb3bacc8a516e4309a5af52e3fb1e2add0daa74f50a7`（与冻结记录一致）。清单内 12 项文件哈希全部核对一致（`metrics.json`、`thresholds.json`，以及 `cnn/`、`cnn_weighted/` 各五个文件）。程序在推理前后各核验一次，固定清单哈希写在 `src/frozen_inference.py` 常量中，缺失/被改动/清单项不符都直接拒绝。

## 三、命令与代码

```powershell
python -m pytest tests -q -rs
python predict_test_set.py --data-root data --artifacts-root artifacts
Get-FileHash -Algorithm SHA256 artifacts/day05/inference/*
python plot_training.py            # 生成报告素材
```

- 新增 `src/frozen_inference.py`：冻结清单核验、严格加载两套冻结模型（校验 `model`/`run`/labels/leads/标准化参数/权重维度，拒绝两套目录对调）、按模型各自标准化一次并按批推理（CPU、`eval()`、禁梯度、尾批保留、一次 sigmoid）、成套发布输出（临时文件 → 校验 → `cnn.csv`、`cnn_weighted.csv`、`inference.json` 顺序替换；任一替换失败回滚旧文件，回滚失败保留备份并提示路径）。
- 新增 `predict_test_set.py`：正式推理入口（只读测试波形，不依赖 `val_before_reload.csv`，不加载训练集波形）。
- 新增 `plot_training.py`：从本地汇总/历史/配置生成 `artifacts/day05/materials/A/` 下素材（`materials.md`、`cooccurrence.png`、`training_curves.png`、`README.txt`）。
- 修改 `fetch_data.py`、`tests/test_fetch_data.py`；新增 `tests/test_frozen_inference.py`、本文件。未改训练路径、`src/model.py`、`train.py`、评分代码、Web、共享依赖与文档以外文件。

## 四、实测结果

- 冻结清单：`manifest SHA256 = d0b1209766b48b18ec10eb3bacc8a516e4309a5af52e3fb1e2add0daa74f50a7`，文件 **12/12** 通过；推理前后两次核验一致，冻结模型与 Day04 冻结文件未被改动。
- 测试数据：2,158 条有效记录，波形 `(2158, 12, 1000)` float32、mV，导联 `I, II, III, AVR, AVL, AVF, V1–V6`；各类阳性数 NORM/MI/STTC/CD/HYP = `963 / 550 / 521 / 496 / 262`；两个模型输出均为 `(2158, 5)` float32，分数有限且在 [0,1]。
- 推理方式：两套模型各自从同一批原始 mV 波形开始，各用自己的 `normalization.json` 参数只变换一次；CPU 8 线程、batch 64（2,158 = 33×64 + 46，尾批保留）、`eval()` + 禁用梯度、一次 sigmoid；未读测试成绩做任何选择。
- 耗时：正式推理总耗时 **11.6 秒**（其中模型推理各约 0.4 / 0.5 秒，其余为读表与读取 2,158 条波形）。
- 输出（`artifacts/day05/inference/`，仅本地/私下交接，不进入 Git）：

| 文件 | 行 × 列 | SHA256 |
|---|---|---|
| `cnn.csv` | 2,158 × 11 | `22ed5cc7f7735779c2a249c873b730cb0bc0a92d7e977546366412fa5bcdc49a` |
| `cnn_weighted.csv` | 2,158 × 11 | `f6fb967d96cc648d57cc1a857655b5a4473c607bb0ec24c72855332bf8601ec3` |
| `inference.json` | — | `faec17087570ce69e07182bf090c110a713c37002144ec6c174be770d6da430e` |

- 表头与 Day03 相同：`ecg_id,y_NORM,y_MI,y_STTC,y_CD,y_HYP,p_NORM,p_MI,p_STTC,p_CD,p_HYP`；UTF-8、逗号分隔、无索引列、按数值编号升序（末条 ecg_id=21826）、原精度分数、无阈值列。
- `inference.json`：`split="test"`、`sample_count=2158`、`labels` 五类有序、`freeze_sha256` 为上面的冻结清单哈希、`sha256` 为两表落盘后的实际哈希、`model_sha256` 为两套 `best.pt` 哈希（`cnn` `159a67f7…`、`cnn_weighted` `b56bd48f…`，均与冻结清单一致）；不包含自身哈希。
- 测试：`pytest tests -q -rs` → **413 passed，0 failed，0 skipped**（保留既有测试并新增：`tests/test_fetch_data.py` 共 11 项、`tests/test_frozen_inference.py` 11 项）。
- 报告素材（`artifacts/day05/materials/A/`，本地）：`materials.md`（来源与划分、标签统计、方法段落、环境、同口径曲线说明）、`cooccurrence.png`（五类共现热图，对角线=各类阳性数）、`training_curves.png`（普通/加权验证损失与验证 macro-AUROC 曲线，星标最佳轮第 12 轮）、`README.txt`。
  - 数据统计：元数据 21,799 条 / 18,869 人；排除 411 条无有效诊断类后保留 21,388 条 / 18,617 人；训练 17,084 / 14,823 人、验证 2,146 / 1,917 人、测试 2,158 / 1,877 人；多标签记录 5,144 条；五类阳性数 9,514 / 5,469 / 5,235 / 4,898 / 2,649，占比 44.48% / 25.57% / 24.48% / 22.90% / 12.39%（分母为保留记录数，占比之和可超过 100%）。
  - 普通模型最佳第 12 轮，验证 macro-AUROC 0.900982；加权模型最佳第 12 轮，0.903269；验证损失均为未加权 BCE（同口径），训练损失普通为未加权 BCE、加权为 `BCEWithLogitsLoss(pos_weight=...)`，数值不可直接比较。

## 五、交接

按[交接与验收](交接与验收.md)，A → C 的 `Day05_A_to_C.zip` 只包含 `artifacts/day05/inference/` 下 `cnn.csv`、`cnn_weighted.csv`、`inference.json`（包内路径从 `artifacts/` 开始，从项目根目录解压）；放在 `artifacts/day05/handoff/`，压缩包 SHA256 与生成版本随交接消息附上（`message_to_C.txt`）。四组方案（A1/A2/B1/B2）由 C 用同一批预测与冻结阈值评分。

## 六、测试与未验证

- 单测覆盖：冻结清单固定哈希与 12 项哈希（含缺项/多项/被改/缺失文件）、两套目录对调与配置错序/标准化错序、权重形状不匹配、尾批、单次标准化与 sigmoid、非有限分数/越界分数、编号重复/乱序、发布拒绝覆盖、第二份写出失败回滚旧文件、回滚失败保留备份并提示路径、`--split test` 只列 fold 10 与患者跨集合拒绝、默认范围保持训练+验证。单测不联网、不跑正式推理、不读真实波形。
- 未验证/说明：未使用 GPU（CPU 8 线程已联测方式）；未重新训练或调整任何冻结参数；测试成绩由 C 评分，本文件不写任何测试指标；第二台电脑复跑属后续任务。

**本人要会讲的两问**
- 为什么同一套预测分数能得到两套判断？同一模型对每条记录输出五个连续分数；fixed（五类 0.50）与 tuned（该模型验证集选出的五个门槛）只是把同一组分数与不同门槛按 `p >= threshold` 比较，判定不同而已；两个模型各一张表，所以四组（A1/A2 用 `cnn.csv`，B1/B2 用 `cnn_weighted.csv`）。
- 为什么今天不能拿测试数据重新算均值和标准差？标准化参数只用训练集拟合，是冻结方案的一部分；用测试集重算会让测试信息进入预处理（数据泄漏），且与训练、重载时使用的参数不一致，同一段波形会变成不同尺度，分数与已冻结阈值不再可比、结果不可复现。
