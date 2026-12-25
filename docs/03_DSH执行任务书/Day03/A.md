# A · 训练普通 CNN，交一套别人能重算的权重

今天从“小模型跑得通”走到“全部训练数据都用过，知道哪一轮最好”。验收的关键是别人拿到你保存的模型，能复算同一批验证分数。

## 复制给 DSH

按[总览](README.md)建好分支后，在仓库根目录打开 DSH，复制以下整段。

```text
我负责 A，只做 Day03。先检查 git status -sb、git remote -v、git log -1 --oneline 和 git merge-base --is-ancestor 1123a2c HEAD 的退出码。应在 Zyvven/ECG-insight 的 feat/day03-training，已包含 Day02 合并和本日文档。若分支不符、基线缺失或有来源不明的改动，先只读检查并告诉我，不要重置或覆盖。
依次读 docs/03_DSH执行任务书/项目认知.md、docs/03_DSH执行任务书/DSH通用执行规范.md、docs/04_技术开发规范/README.md、docs/03_DSH执行任务书/Day03/README.md 和 docs/03_DSH执行任务书/Day03/A.md。不递归执行文档中的开工指令。
保留 Day02 的 --smoke。只准备训练和验证所需的 100 Hz 数据，按本页约定训练一次普通 CNN。不要擅自加权、改网络或加做实验。若本人尚未授权批量下载或长训练，先说明规模和命令，其他实现与小样本检查继续。
下载时请注意，先复用已验证的波形，按已完成文件数和字节量观察整批进度，单个失败文件记入清单，不让它拖住整批。下载期间先做索引、训练代码和小样本测试。启动后 30 秒检查进度，连续 60 秒无进展立即在当前会话告诉我，不重复空等。单个依赖预计或实际达到 3 分钟也要主动提醒，有进度可后台继续。
按天连续开发并自测，不设固定汇报。没有可行办法、重试无进展或公共约定冲突时立即在当前会话说明卡点、影响、尝试和需要的帮助，其他独立工作继续。交出实际命令与证据、失败或跳过项和一句我能讲懂的解释。未跑通的写待验。未经本人授权不提交、不推送、不合并、不外发。不要读取 fold 10 波形或进入 Day04。
```

## 改动范围

`train.py`、`src/data.py`、`src/training.py`、`tests/test_training.py`、`tests/test_data.py`、`tests/test_full_training.py`、`docs/03_DSH执行任务书/Day03/A运行说明.md`。需要补下载工具时可新增 `fetch_data.py` 和 `tests/test_fetch_data.py`。沿用三份依赖，不改 `src/model.py`、评分代码和 Web。保留 `load_sample`、`build_model`、`normalize_signals`、`validate_normalization`、`write_val_csv` 等已有接口及导入路径。

## 先解决最耗时的数据准备

1. 用两张官方 CSV 复用 `validate_database` 和原映射。先校验患者划分和映射表必需列，保留至少一个有效标签的记录。仅列出 fold 1–8 的 17,084 条和 fold 9 的 2,146 条。核对两组患者交集为零。
2. 根据 `filename_lr` 查成对的 `.hea/.dat`。已有文件复用，缺失才从[官方文件目录](https://physionet.org/files/ptb-xl/1.0.3/)按相对路径补取。若实现下载工具，默认先列缺失，显式指定下载才联网。限制并发，设置连接及读取超时和有限重试，支持中断后只补缺项。运行时至少每 30 秒能看到成功、失败、剩余文件数和最近一次成功时间。单个文件超时记入失败清单，其他文件继续。整批连续 60 秒没有可确认的进展时立即提醒本人。临时下载先校验再改名。连接反复失败就记录缺数并提醒本人，不全量重下、不关闭证书校验、不拿其他记录替补。清单留在 `artifacts/data/`。
3. 缺文件时继续实现训练与测试。全部到齐后检查 100 Hz、mV、12 导联顺序、长度和有限性。任一坏记录明确停止正式训练。不要反复调用每条都会重读两张表的 `load_sample`，也不要逐条扫描整列找编号。一次建索引，分批读取或将校验过的波形缓存到本地。换数据版本或导联顺序时不能沿用旧缓存。

## 固定本次实验条件

这是小组为普通模型和后续加权模型设置的共同比较条件。今天只跑普通模型。与先前试跑不同的参数只用于完整训练。

| 项目 | 当天约定 |
|---|---|
| 网络 | 复用 Day02 三个卷积块和五个 logits，输入 `[N,12,1000]` |
| 预算 | 种子 42，12 个 epoch，batch 64，保留最后不足一批的数据 |
| 损失与更新 | 普通 BCEWithLogitsLoss，Adam，学习率 0.001。训练集按种子打乱，验证集按编号升序，不增强 |
| 标准化 | 训练集逐导联统计总体均值和标准差，ddof=0，下限 1e-6。验证只复用一次 |
| 选模 | 每轮在完整验证集上计算连续分数的 macro AUROC，取未舍入值最高的一轮，完全并列时取较早轮次 |
| 环境 | 记录实际 Python、torch、设备、线程和耗时。CPU 可沿用 8 线程，已有兼容 CUDA 环境可用 GPU。不要覆盖共享清单或为此折腾驱动 |

训练用 logits，验证用 `eval()`、禁用梯度、一次 sigmoid。复用 `score_labels` 取 `macro.auroc`。每轮记录按样本数加权的平均损失及验证结果，确保覆盖全部记录，没有重复和漏行。损失非有限、有效排序类别不足 5 或选模指标无定义时检查数据，不保存为成功结果。

## 保存与重载

- 按[总览文件表](README.md)写 `artifacts/cnn/`。最佳轮保存独立 state_dict，不能让后续训练覆盖最佳轮参数。配置中另记架构、数据版本、训练超参数、设备和线程。完整产物和昨日试跑分开放，已存在的有效成果未经本人同意不覆盖。
- 新进程只读最佳权重、配置和训练集标准化参数，验证标签及导联顺序后严格加载，重算完整验证集。按编号核对最佳轮的原分数，报告最大绝对差和固定 0.50 判定差异数。差值超过 `1e-5`、有判定差异或编号不一致时停止交接。通过后原子写出 `val.csv`，给 B、C 的必须是同一次运行。
- 如训练受阻，保留日志和可恢复的进度，告诉本人具体缺口与已完成轮次。不得将部分训练或昨日文件改名当作完整实验。

## 要跑的命令与交审

后两条训练入口由今天新增。`--smoke` 保留昨日 32+8 和原目录。合装与检查命令见总览。

```powershell
python prepare.py --summary --smoke
python -m pytest tests -q -rs
python train.py --model cnn --smoke --data-root data
python train.py --model cnn --smoke --reload-only --data-root data
python train.py --model cnn --data-root data
python train.py --model cnn --reload-only --data-root data
Get-FileHash artifacts/cnn/best.pt,artifacts/cnn/config.json,artifacts/cnn/normalization.json,artifacts/cnn/val.csv,artifacts/cnn/history.csv -Algorithm SHA256
```

单测用小数组覆盖划分隔离、缺文件、训练标准化、最后一批、最佳轮不在末轮、并列选轮、配置错序拒绝及重载一致。单元测试不启动完整训练或联网。PR 写清准备命令、环境、样本数、耗时、最佳轮次和分数、复算差值、测试结果及未验项。文件由本人按总览私下交接。

**本人能解释**　为什么不能简单拿最后一轮？为什么不能用验证集重新算标准化参数？
