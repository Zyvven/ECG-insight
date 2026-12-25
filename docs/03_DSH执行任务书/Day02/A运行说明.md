# Day02 A 运行说明 · 小规模 CNN 训练与重载

**用途**：用 32 条训练 + 8 条验证记录跑通一次最小 CNN，证明保存模型后新进程重载仍能给出同样的五个分数。
**分支**：`feat/day02-training`（基线 `f359f89`，已含 Day01 三个合并）。
**范围**：只做 1 个 epoch、4 次更新、8 条验证预测；不做全量训练、类别加权、阈值搜索和测试集推理。

## 一、环境

实测环境：Windows x64、Python 3.12.10、项目独立虚拟环境 `.venv/`。

| 包 | 版本 | 来源 |
|---|---|---|
| numpy | 2.5.5 | PyPI（沿用 `requirements/data.txt`） |
| pandas | 3.1.2 | PyPI |
| wfdb | 6.3.0 | PyPI |
| scikit-learn | 1.9.0 | PyPI（沿用 `requirements/evaluation.txt`） |
| pytest | 9.2.0 | PyPI |
| torch | 2.16.0（安装后本地版本 `2.16.0+cpu`） | PyPI，Windows 上为 CPU 构建 |

安装（三份清单一起装，不降级 NumPy）：

```powershell
python -m pip install -r requirements/data.txt -r requirements/evaluation.txt -r requirements/training.txt
python -m pip check
```

`requirements/training.txt` 只记录本轮新增的直接依赖 `torch==2.16.0`，并写明来源与 CPU 复现命令。
不会激活虚拟环境时，用 `.\.venv\Scripts\python.exe` 代替下面的 `python`。

## 二、数据准备

- 从 PTB-XL v1.0.3 官方站点获取 `ptbxl_database.csv`、`scp_statements.csv`，放到 `data/`（已在 `.gitignore` 中，不进仓库）。
- 复用 `src/data.py`：先校验原表（患者不跨 fold 1–8/9/10 集合），再按 `parse_scp_codes` + `labels_from_codes` 映射五类标签并排除全零记录。
- 选样规则：按数值型 `ecg_id` 升序，训练取 fold 1–8 且至少一个阳性标签的前 32 条，验证取 fold 9 且至少一个阳性标签的前 8 条。编号先选定再检查文件；缺文件直接失败，不跳到其他记录。
- 波形按 `filename_lr` 从官方站点取同名 `.hea`、`.dat`，放在 `data/records100/...`。**不读 fold 10 波形。**
- 实际训练/验证编号写在本地 `artifacts/day02/cnn/config.json`，不进入公开仓库。

全库 100 Hz 文件进度：本机目前 **40 / 21799** 对 `.hea`/`.dat`（仅本轮 32+8 所需，训练 32/32、验证 8/8 齐全）。后续全量训练前还需按 `filename_lr` 下载其余 **21759** 对的同名 `.hea`、`.dat`（逐条获取、校验存在与导联顺序，不递归整站）。

## 三、运行命令

在仓库根目录执行（已验证虚拟环境）：

```powershell
python -m pip install -r requirements/data.txt -r requirements/evaluation.txt -r requirements/training.txt
python -m pip check
python prepare.py --summary --smoke
python train.py --model cnn --smoke --data-root data
python train.py --model cnn --smoke --reload-only --data-root data
python -m pytest tests -q -rs
Get-FileHash artifacts\day02\cnn\val.csv -Algorithm SHA256
```

可选 `--artifact-dir` 指定产物目录（默认 `artifacts/day02/cnn`）。

## 四、产物（均在本地 `artifacts/day02/cnn/`，已被 `.gitignore` 忽略）

| 文件 | 内容 |
|---|---|
| `smoke.pt` | 模型 `state_dict`（试跑权重，不是正式权重） |
| `config.json` | 试跑标识、架构、种子 42、batch 8、轮次 1、导联顺序、标签顺序、选样规则、训练/验证编号、每次更新 loss、参数最大变化、耗时 |
| `normalization.json` | 训练集逐导联均值、总体标准差、标准差下限 `1e-6` |
| `val.csv` | 重载后导出的 8 行验证表，表头固定 11 列，分数为原始精度 |
| `val_before_reload.csv` | 训练进程结束时（重载前）的 8 行对照分数，仅本地用于比较 |

## 五、本次实测结果（CPU）

- 训练 32/32 条、验证 8/8 条文件齐全；导联顺序为 `I, II, III, AVR, AVL, AVF, V1–V6`。
- 更新次数：**4**（1 epoch × 32 条 / batch 8），每次更新 loss：`0.710319, 0.697580, 0.686500, 0.679931`，均为有限值。
- 训练前后参数最大变化：`4.011255e-03`（大于 0，说明反向传播已更新参数）。
- 训练耗时约 3.48 秒；重载耗时约 2.14 秒（CPU，torch 2.16.0+cpu）。
- 重载前后按 `ecg_id` 比较 8 条验证分数：**最大绝对差 `0.000e+00`**（上限 `1e-5`），通过。
- `val.csv`：8 行数据、11 列；表头逐字为
  `ecg_id,y_NORM,y_MI,y_STTC,y_CD,y_HYP,p_NORM,p_MI,p_STTC,p_CD,p_HYP`；
  SHA256 见本次运行输出（文件内容只留本地，不结群、不进 PR）。
- `pytest tests -q -rs`：**86 passed**（`test_data.py` 24、`test_metrics.py` 47、`test_training.py` 15），无 skipped。

## 六、标准化参数为什么必须保存

模型输入是“仅用训练集 32 条算出的逐导联均值/标准差”标准化后的波形。推理、重载、换机器测试都必须复用同一组参数：如果验证时重新算一套均值/标准差，同一段波形会被换成不同尺度，分数就不可比；而且用了验证集统计量等于让验证信息进入预处理，破坏了训练/验证隔离，重载前后差异也不再只反映权重本身。

实现上只从训练集拟合（每导联 12 个均值、12 个标准差，总体标准差 ddof=0，标准差下限 1e-6 并写入 `normalization.json`）；验证和重载读取该文件、校验导联顺序和长度后**只变换一次**，原始波形数组不被修改；缺失字段、顺序不符、长度不对、非有限值或低于下限都会报错。

## 七、测试覆盖

`tests/test_training.py`（15 个）：模型输出 `[batch, 5]` 与 sigmoid 范围、错误输入形状拦截、单批 loss 有限且参数被更新、32 条=4 次更新、标准化只用训练集且不改原始波形、标准差下限、非有限值拒绝、导联顺序/缺字段校验、保存重载分数一致、CSV 表头逐字与往返精度、按 id 比较最大差、选样只取 fold 范围且训练/验证不重叠、缺波形文件报错、缺试跑产物返回非零、缺波形时 `--smoke` 返回非零。

## 八、未验证与说明

- 未使用 GPU（本机有 RTX 4060，本次按任务要求只用 CPU 跑通）；未测试 GPU 上的数值差异。
- 8 条验证记录太少，不能评价模型好坏；本次只证明训练、保存、重载、导出的流程能配合。
- 未读取 fold 10 波形、未在测试集上推理、未选最佳模型、未做类别加权。
- 试跑文件名为 `smoke.pt`，不会覆盖今后的正式权重（如 `best.pt`）。
- 全库 100 Hz 波形未下载齐全（40/21799 对），后续按 `filename_lr` 批量补齐后再做正式训练。
