# Day03 A 运行说明 · 完整普通 CNN 训练与重载

**用途**：用全部有效训练记录（fold 1–8，17,084 条）训练普通一维 CNN，在完整验证集（fold 9，2,146 条）上按 macro AUROC 选最佳轮，并证明新进程重载 `best.pt` 能复算同一批验证分数。
**分支**：`feat/day03-training`（基于 main `f0a6c51`，含 Day02 三个合并）。
**范围**：只训练普通模型；不训练加权模型、不搜索阈值、不读 fold 10 波形、不做测试集推理。

## 一、环境

实测环境：Windows x64、Python 3.12.10、项目独立虚拟环境 `.venv/`，CPU 8 线程（`torch.set_num_threads(8)`）。
依赖沿用三份清单，未改版本、未新增包：

| 包 | 版本 |
|---|---|
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| wfdb | 6.3.0 |
| scikit-learn | 1.9.0 |
| pytest | 9.2.0 |
| torch | 2.16.0（本地版本 `2.16.0+cpu`） |

```powershell
python -m pip install -r requirements/data.txt -r requirements/evaluation.txt -r requirements/training.txt
python -m pip check
```

不会激活虚拟环境时用 `.\.venv\Scripts\python.exe` 代替 `python`。

## 二、数据准备

- 官方来源：PTB-XL v1.0.3（`https://physionet.org/files/ptb-xl/1.0.3/`）。两张 CSV 在 `data/`，波形按 `filename_lr` 存放于 `data/records100/...`。
- 复用 `src/data.py`：`validate_database` 先校验原表患者不跨 fold 1–8/9/10 集合，再按 `labels_from_codes` 映射五类标签并排除全零记录；`split_ids` 只列 fold 1–8 的 17,084 条和 fold 9 的 2,146 条，核对两组患者交集为零。未读取 fold 10 波形。
- 补齐工具 `fetch_data.py`：默认只列缺失（不联网）；加 `--download` 才按相对路径逐文件补取。先用官方目录做一次 302 探测得到官方镜像根（`physionet-open.s3.amazonaws.com`），再按相对路径下载；限制并发（默认 16）、连接/读取超时 20 秒、单个文件最多重试 3 次、支持中断后只补缺项；临时写 `.part`，整对校验 12 导联/100 Hz/1000 点/mV/16 位/24000 字节后才改名；每 10 秒打印成功、失败、剩余文件数和最近一次成功时间，连续 60 秒无进展会打印提醒；清单写入 `artifacts/data/day03_manifest.json`（仅本地）。

```powershell
python fetch_data.py                 # 只检查并写清单
python fetch_data.py --download      # 显式联网补齐缺失
```

本次实测：批量补取 19,144 条记录，成功 19,121 条，23 条失败（并发 24 时临时端口耗尽导致的代理连接失败）；按清单用 4 路并发重试 23 条全部成功。最终 **19,230 / 19,230** 条文件齐全（训练 17,084、验证 2,146；共 457.5 MB `.hea` + `.dat`），无 `.part` 残留。

## 三、训练约定

| 项目 | 本次使用 |
|---|---|
| 网络 | 复用 `src/model.py` 的 `build_model()`：三个卷积块（16/32/64）+ 全局平均池化 + 线性层输出 5 个 logits，输入 `[N,12,1000]` |
| 预算 | 种子 42、12 个 epoch、batch 64（保留最后不足一批）、Adam 学习率 0.001、`BCEWithLogitsLoss` |
| 打乱 | 训练集按种子打乱（第 k 轮用 seed+k−1）；验证集按 `ecg_id` 升序，不增强 |
| 标准化 | 只从 17,084 条训练记录逐导联统计总体均值/标准差（ddof=0），下限 1e-6；验证只复用一次 |
| 选模 | 每轮在完整 2,146 条验证集上算连续分数的 macro AUROC（复用 `src.metrics.score_labels` 的 `macro.auroc`），取未舍入值最高的一轮，完全并列取较早轮次 |
| 环境 | CPU 8 线程，记录 Python/torch/设备/线程与耗时 |

## 四、运行命令

```powershell
python prepare.py --summary --smoke
python -m pytest tests -q -rs
python train.py --model cnn --smoke --data-root data
python train.py --model cnn --smoke --reload-only --data-root data
python train.py --model cnn --data-root data
python train.py --model cnn --reload-only --data-root data
Get-FileHash artifacts\cnn\best.pt,artifacts\cnn\config.json,artifacts\cnn\normalization.json,artifacts\cnn\val.csv,artifacts\cnn\history.csv -Algorithm SHA256
```

## 五、本次实测结果

- 数据：训练 17,084/17,084、验证 2,146/2,146 条文件齐全，形状分别为 `(17084, 12, 1000)` 与 `(2146, 12, 1000)`，`float32`，导联 `I, II, III, AVR, AVL, AVF, V1–V6`。
- 每轮 `history.csv`（`epoch,train_loss,val_loss,val_macro_auroc`）：

| epoch | train_loss | val_loss | val_macro_auroc |
|---|---|---|---|
| 1 | 0.485067 | 0.417924 | 0.813763 |
| 2 | 0.389732 | 0.376308 | 0.858824 |
| 3 | 0.357475 | 0.353954 | 0.874608 |
| 4 | 0.343297 | 0.348791 | 0.879928 |
| 5 | 0.331456 | 0.336312 | 0.885742 |
| 6 | 0.321813 | 0.341391 | 0.890858 |
| 7 | 0.316433 | 0.329042 | 0.892400 |
| 8 | 0.310905 | 0.325707 | 0.894521 |
| 9 | 0.305842 | 0.323015 | 0.895364 |
| 10 | 0.302086 | 0.320055 | 0.896495 |
| 11 | 0.298146 | 0.314759 | 0.900432 |
| 12 | 0.294824 | 0.312206 | 0.900982 |

- **最佳轮：第 12 轮**，`best_macro_auroc = 0.9009820750023385`（未舍入值）；每次更新 267 次/轮（17,084 / 64 = 266.94，最后一轮不足一批保留）。
- 训练阶段总耗时 **261.7 秒**（含读取 19,230 条波形与 12 轮训练；单轮约 6.8–7.5 秒）。
- 新进程 `--reload-only`：只读 `best.pt`/`config.json`/`normalization.json`，重算 2,146 条验证分数，与最佳轮原分数按 `ecg_id` 比较 **最大绝对差 0.0**（上限 1e-5），**固定 0.50 判定差异 0 个**，耗时 22.6 秒；通过后原子写出 `val.csv`（2,146 行数据 × 11 列）。
- `pytest tests -q -rs`：**177 passed**（0 failed、0 skipped）；其中 `tests/test_training.py` 19、`tests/test_full_training.py` 8、`tests/test_fetch_data.py` 7、`tests/test_data.py` 25。

### 产物（`artifacts/cnn/`，本地，已忽略）

| 文件 | 大小 | SHA256 |
|---|---|---|
| `best.pt` | 44,941 B | `159A67F739359D6657B5E7CE2D1D12DC096205FBDA9BA352E3C00FCA9625A5C6` |
| `config.json` | 1,630 B | `E77F98C4F4D90E772585C9E37C0FA2EBCE9A87DCEA4A06A54883AF8C3FE35A70` |
| `normalization.json` | 863 B | `8C0435C55D394B8DAAD3144BD4E5AD85A6B1573EB60923D60CC1E118FF632229` |
| `val.csv` | 249,079 B | `D14142CE93866491F311733200F8AD3F7B18E6016A818992519FCAF4E6ED43B8` |
| `history.csv` | 773 B | `4697F79B55C2F6E2AF034BF3D4521FD8CC19CDAE69ECE45527B1AAF63AEB2316` |

`val_before_reload.csv` 为最佳轮原分数对照（仅本地）。`config.json` 记录 `run="full"`、`model="cnn"`、labels/leads、seed=42、epochs=12、batch_size=64、best_epoch=12、best_macro_auroc、train_count=17084、val_count=2146、设备/线程/版本/耗时。重载前会校验 labels、leads、run/model、样本数与 epoch 合法性，不一致直接拒绝而不重排。

## 六、测试覆盖（本轮新增/补充）

- `test_full_training.py`：按种子打乱且覆盖全部样本、最后不足一批保留（10 条 / batch 4 → 3 次更新）、macro AUROC 复用 `score_labels` 且要求 5 类均有效、`eval()` + 禁梯度覆盖全量且结果确定、最佳轮不在末轮、并列取较早轮、历史表表头与原子写入、配置顺序/缺失/越界拒绝、0.50 边界判定差异计数。
- `test_fetch_data.py`：默认只列缺失不联网、已有文件复用、只补缺失并校验后改名、坏头/坏单位/坏字节数拒绝且清理 `.part`、单文件失败记入清单而不拖垮整批。
- `test_training.py`（Day02 保留）+ `test_data.py` 新增 `split_ids` 划分/全零排除测试；`--smoke` 与原有 `load_sample`/`build_model` 等接口保持不变。

## 七、未验证与说明

- 未使用 GPU（本机有 RTX 4060，本次按任务要求与已联测的 CPU 8 线程方式跑通）；未测试不同线程数下的数值差异（Day02 记录过 8 与 16 线程最大分差约 5.96e-8）。
- 未训练加权模型、未搜索阈值、未读 fold 10 波形、未做测试集推理。
- 完整产物来自同一次运行：`best.pt`/`config.json`/`normalization.json`/`val.csv`/`history.csv` 一并交接，接收方需核对 SHA256 并保存到相同相对路径。
- 为什么不能简单拿最后一轮：验证集指标每轮会波动，按约定的选模规则取未舍入 macro AUROC 最高的一轮（并列取较早）更公平；本次恰好第 12 轮最高。
- 为什么不能用验证集重算标准化参数：那会让验证集的分布信息进入预处理（数据泄漏），且同一输入在重载时会被换成不同尺度，分数不可比。
