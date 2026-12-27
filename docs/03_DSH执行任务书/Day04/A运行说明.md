# Day04 A 运行说明 · 加权 CNN 训练（只改训练损失）

**用途**：复用 Day03 的数据、网络、初始化与训练预算，只把训练损失换成带 `pos_weight` 的 `BCEWithLogitsLoss`，看能否减少少见标签的漏报；验证损失仍用未加权 BCE 以便横向比较。
**分支**：`feat/day04-training`（基于 main `f4c2ec9`，含 Day03 三个合并与 `379f35f` 保护修复）。
**范围**：只训练 `cnn_weighted`；不重训普通模型、不调门槛、不读 fold 10 波形、不做测试集推理。

## 一、环境与数据

- 环境与 Day03 相同（未改依赖）：Windows x64、Python 3.12.10、CPU 8 线程，torch 2.16.0+cpu、numpy 2.5.5、pandas 3.1.2、wfdb 6.3.0、scikit-learn 1.9.0、pytest 9.2.0。
- 复用昨天两张 CSV 与 19,230 对 100 Hz 文件（训练 17,084 条 fold 1–8、验证 2,146 条 fold 9），无下载、无缺失。
- 训练前后核对 Day03 普通模型五个文件（`artifacts/cnn/` 的 best.pt、config.json、normalization.json、history.csv、val.csv）的 SHA256 与基线一致；`artifacts/day02/` 与 Day03 文件只读，未改动。

## 二、只改训练损失

- 权重按列由训练标签计算：`pos_weight = (N - P) / P`，`N = 17084`，`P` 为该类训练集阳性数。训练前检查标签为 0/1、每类正负例都存在、权重为有限正值；任务书给出的阳性数只用于数据版本核对，不参与计算。
- 训练损失：`BCEWithLogitsLoss(pos_weight=...)`，`pos_weight` 为 float32、与 logits 同设备（CPU），只加权阳性项；验证损失：未加权 `BCEWithLogitsLoss`。
- 其余条件与 Day03 相同：同网络、同种子 42、第 k 轮打乱 `42+k-1`、batch 64（尾批保留）、Adam 0.001、12 轮；标准化只用训练集（ddof=0，std_floor=1e-6），核对与 Day03 普通版逐值一致（normalization.json 哈希相同）。

本次实测阳性数与权重：

| 类别 | 训练集阳性数 P | pos_weight = (17084−P)/P |
|---|---:|---:|
| NORM | 7596 | 1.2490784623486044 |
| MI | 4379 | 2.9013473395752456 |
| STTC | 4186 | 3.0812231247013857 |
| CD | 3907 | 3.372664448425902 |
| HYP | 2119 | 7.062293534686173 |

## 三、命令

```powershell
python -m pytest tests/test_full_training.py -q
python -m pytest tests -q -rs
python train.py --model cnn_weighted --data-root data
python train.py --model cnn_weighted --data-root data --reload-only
Get-FileHash -Algorithm SHA256 artifacts/cnn_weighted/best.pt,artifacts/cnn_weighted/config.json,artifacts/cnn_weighted/normalization.json,artifacts/cnn_weighted/history.csv,artifacts/cnn_weighted/val.csv
```

## 从头训练与复核已发布模型

已有 Day03 原始交接包时，保留 `artifacts/cnn/` 的五个文件，无需重训。程序按已发布的五个 SHA256 核对它们。要在另一台电脑从头训练，请在独立工作目录中依次执行以下命令，保留已有实验文件。

```powershell
python train.py --model cnn --data-root data
python train.py --model cnn --reload-only --data-root data
python train.py --model cnn_weighted --data-root data
python train.py --model cnn_weighted --reload-only --data-root data
```

普通模型重载并核对分数后，会在模型目录内写入 `baseline.sha256.json`。加权训练开始和结束时都要核对五个文件，结束时还会与开训前的快照比较。训练耗时、环境版本等可随本次运行变化。校验失败先核对文件来源，保留原文件与清单。不要把本机清单混进 Day03 交接包。加权训练继续使用 `artifacts/cnn/` 作为普通版的对照目录。

## 四、实测结果

- `pytest tests -q -rs`：**317 passed**（0 failed、0 skipped）；新增 `tests/test_weighted_training.py` 21 项。
- 加权训练：12 轮、每轮 267 次更新（17,084/64，末批保留），训练总耗时 **203.7 秒**（含读取 19,230 条波形），CPU 8 线程。
- 每轮历史（`history.csv`，train_loss 为加权口径，val_loss 为未加权）：

| epoch | train_loss | val_loss | val_macro_auroc |
|---|---|---|---|
| 1 | 0.860836 | 0.482032 | 0.831426 |
| 2 | 0.726538 | 0.480410 | 0.864515 |
| 3 | 0.672330 | 0.439342 | 0.879101 |
| 4 | 0.641364 | 0.419778 | 0.886169 |
| 5 | 0.621893 | 0.442772 | 0.890437 |
| 6 | 0.606731 | 0.468079 | 0.893773 |
| 7 | 0.598192 | 0.435518 | 0.895480 |
| 8 | 0.589122 | 0.389187 | 0.896730 |
| 9 | 0.581992 | 0.386341 | 0.897441 |
| 10 | 0.571966 | 0.405410 | 0.899636 |
| 11 | 0.566770 | 0.390947 | 0.902644 |
| 12 | 0.559782 | 0.404700 | 0.903269 |

- **最佳轮：第 12 轮**，`best_macro_auroc = 0.9032694311182317`（未舍入值）；每轮按验证集 macro AUROC 选轮、并列取早。
- 加权模型重载（新进程 `--reload-only`）：只读 `best.pt`/`config.json`/`normalization.json`，重算 2,146 条验证分数，与最佳轮原分数按 `ecg_id` 比较 **最大绝对差 0.0**（上限 1e-5）、**固定 0.50 判定差异 0 个**，耗时 21.6 秒；通过后原子写出 `val.csv`（2,146 行 × 11 列，表头与 Day03 相同）。
- Day03 普通模型五个文件训练前后 SHA256 一致（未被改动）；`cnn` 与 `cnn_weighted` 两个目录互不混用。

### 加权模型产物（`artifacts/cnn_weighted/`，本地，已忽略）

| 文件 | SHA256 |
|---|---|
| `best.pt` | `B56BD48FD8EC3219A27E7513D3F63A64F87928FF62C88197236B1DB60916D836` |
| `config.json` | `5F4447512D13911E62A1E9E53BC5DC57CCA0142E7F3071FD30C6E2BAA139EFB4` |
| `normalization.json` | `8C0435C55D394B8DAAD3144BD4E5AD85A6B1573EB60923D60CC1E118FF632229`（与普通版相同） |
| `history.csv` | `029F50E9116EE197A07BBD2993DCA35BF8CB3693E9C007B3C519CC1E91D06978` |
| `val.csv` | `FC256424D16B9E704EEE09F33C958E4EE2CB5A3D40F0CA13B11CB4B43F1FBC26` |

`config.json` 保留 Day03 字段（`run="full"`、`model="cnn_weighted"`、labels/leads、seed、epochs、batch_size、best_epoch、best_macro_auroc、train_count、val_count 等），新增 `train_positive_counts` 与 `pos_weight`（五元素数组，固定标签顺序），并记录训练/验证损失口径、设备、线程、版本与耗时。`val_before_reload.csv` 为最佳轮原分数对照（仅本地）。

## 五、保护与拒绝

- `artifacts/cnn_weighted/` 或 `artifacts/cnn/` 只要存在任一产物（含 `val_before_reload.csv` 或中断残留），默认不覆盖并提示用 `--reload-only`；需本人确认后显式 `--overwrite` 才覆盖。
- `cnn_weighted` 不能写入普通模型目录 `artifacts/cnn`，`cnn` 也不能写入 `artifacts/cnn_weighted`，否则报错。
- `--model cnn_weighted --smoke` 被拒绝（`--smoke` 仅用于 cnn 的 Day02 小规模试跑）；`cnn`、`--smoke`、`--reload-only` 原有行为保留。
- 重载前校验配置：模型类型、运行模式、五类名称与顺序、导联、样本数、epoch/best_epoch、`train_positive_counts` 与 `pos_weight` 与当前训练数据一致，以及权重严格加载与维度匹配；错配直接报错、不重排、不写 `val.csv`。

## 六、测试覆盖（`tests/test_weighted_training.py`，21 项）

人工数组（4 条每列 1 个正例）权重为 3；无正例/无负例、非 0/1 标签、预期阳性数不符拒绝；带 `pos_weight` 的损失只在阳性项乘权重（与手工逐元素计算一致）；改验证标签不影响权重；验证损失保持未加权；目录冲突与部分产物（6 种残留组合）保护且文件不被改动；普通版拒绝写入加权目录；`cnn_weighted --smoke` 组合被拒绝；错模型重载在读取数据前即拒绝且旧 `val_before_reload.csv` 不被改动；缺产物返回非零；加权配置缺失/顺序/长度/模型类型不符拒绝；Day03 文件被改动或缺失能被检出。

## 七、未验证与说明

- 未使用 GPU；未测不同线程数的数值差异；未做阈值搜索与测试集推理（属于 C 与后续流程）。
- 加权训练损失的数值与未加权损失不能直接比较，只能横向看验证集指标与固定 0.50 判定变化。
- **为什么 HYP 的 7.06 是训练损失权重，不能乘到网页分数上**：`pos_weight` 只在训练时放大 HYP 阳性样本对损失的贡献，让模型更重视少见类；训练结束后模型输出已经是正常的 sigmoid 概率，网页应按原值 `p >= 0.50` 判定、必要时由评估阶段单独选阈值。若把分数再乘以 7.06，会破坏概率刻度与判定口径，同一模型在不同入口给出不一致的答案。
