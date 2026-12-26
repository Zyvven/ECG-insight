# Day03 C 运行说明 · 完整验证集评分与最佳轮次核对

本说明只覆盖 Day03 的小规模正式验证流程：用官方两张 CSV 独立构造全部有效
fold 9 参考（2,146 条），核对 A 的 `artifacts/cnn/` 产物后按固定门槛 0.50
评分，并生成汇总。保留 Day02 的 `--smoke` 8 条回归流程。

## 输入与前置核对

- 依赖：项目独立 Python 3.12 环境。C 的读表、评分和单元测试只需要
  `requirements/data.txt` 与 `requirements/evaluation.txt`；运行全量 Python 测试
  需要三份清单（含 `requirements/training.txt` 中的 torch）。先查现有环境和缓存，
  已满足就不重复安装；训练依赖下载受阻时先跑评估相关测试，全套测试标待验。
- 官方表：`data/ptbxl_database.csv`、`data/scp_statements.csv`。C 只读这两张表，
  不读取验证波形，也不读取 fold 10 波形。
- A 的完整模型产物：`artifacts/cnn/config.json`、`history.csv`、`val.csv`
  （与预测表同目录）。`val.csv` 表头与 Day02 相同：

```text
ecg_id,y_NORM,y_MI,y_STTC,y_CD,y_HYP,p_NORM,p_MI,p_STTC,p_CD,p_HYP
```

- 收到文件后，先按总览核对 A 提供的生成版本和 SHA256；本地复算：

```powershell
Get-FileHash artifacts/cnn/config.json,artifacts/cnn/history.csv,artifacts/cnn/val.csv -Algorithm SHA256
```

  版本或校验值不一致时请 A 重新交接，不在本地改写 A 的文件。完整流程不读取
  `best.pt`，不重新训练。

## 运行命令

```powershell
python -m pip check
python -m pytest tests -q -rs
python evaluate.py --smoke --split val --model cnn --data-root data --predictions artifacts/day02/cnn/val.csv
Get-FileHash artifacts/cnn/config.json,artifacts/cnn/history.csv,artifacts/cnn/val.csv -Algorithm SHA256
python evaluate.py --split val --model cnn --data-root data --predictions artifacts/cnn/val.csv
```

`--smoke` 保留 Day02 的 8 条流程与 `artifacts/day02/cnn/metrics.json`；省略
`--smoke` 进入完整模式，只接受 `--split val` 与 `--model cnn`，拒绝 `--split test`。
完整模式成功时写出：

- `artifacts/cnn/metrics.json`：`val → cnn → fixed → 标签名或 macro、micro`
  四级结构，保留 `score_labels` 全部字段，UTF-8 标准 JSON，`allow_nan=False`。
- `artifacts/cnn/validation_summary.md`：本地可读汇总，标题为
  「验证集 · 普通 CNN · 固定 0.50」，含样本数、2,146 与 10,730 的次数、七行指标、
  各类 FP/FN、召回率最低类别及漏报数量与漏报比例的区别；不含逐条编号或预测，
  并注明不代表临床有效性。

## 完整模式校验

1. **独立参考**：复用 `src/data.py` 的 `validate_database` 与标签映射，先排除
   五列全零，再取全部有效 fold 9 并按数值型 `ecg_id` 升序；条数必须正好
   **2,146**。不沿用 `limit=8`，也不截取前 2,146 掩盖数量异常。
2. **预测表**：复用严格读表与 `align_records`；11 列表头逐字一致，编号必须为整数
   且唯一，两侧编号集合完全相等，五位真值与独立参考逐位一致，分数有限且位于
   [0,1]。完整模式拒绝 8 行试跑表，试跑模式也拒绝完整表；缺行、多行、重复、
   替换编号、非二值真值（如 0.8）或 NaN/Inf 都拒绝评分。原 `val.csv` 不被修改。
3. **config.json**：必须是 JSON 对象且含 `run`、`model`、`labels`、`leads`、
   `seed`、`epochs`、`batch_size`、`best_epoch`、`best_macro_auroc`、
   `train_count`、`val_count`。要求 `run=full`、`model=cnn`、五类顺序
   `NORM, MI, STTC, CD, HYP`、12 个不重复非空导联名、`seed=42`、`epochs=12`、
   `batch_size=64`、`train_count=17084`、`val_count=2146`；`best_epoch` 在
   1–12 内，`best_macro_auroc` 为 [0,1] 内的有限数值。
4. **history.csv**：表头必须是 `epoch,train_loss,val_loss,val_macro_auroc`，
   轮次从 1 开始连续递增且正好与配置的 12 轮一致，各项有限，
   `val_macro_auroc` 在 [0,1] 内。最佳轮取未舍入验证 macro AUROC 最高的一轮，
   完全并列取最早，必须与 `config.json` 的 `best_epoch` 一致。
5. **最佳轮次一致性**：比较历史该轮值、`config.json` 的 `best_macro_auroc`、
   从预测表复算的宏观 macro AUROC；三者最大绝对差超过 **1e-6** 时报告差值并
   失败，不发布结果。复算结果必须显示有效排序类别数为 5。
6. **失败与原子性**：输入缺失、校验失败或最佳轮次不一致时返回非零，不更新已有
   `metrics.json` / `validation_summary.md`，不留下冒充成功的临时文件，不修改
   A 的输入文件。所有检查通过后才写出结果。

## 本地已验证范围与待验

本地单元测试用 Day01 四条模拟题、人工小表和 2,146 条合成小数据覆盖：完整参考
精确条数与升序、试跑与完整互拒、配置/历史/最佳轮次与阈值 1e-6、乱序结果不变、
替换编号/改标签/删行/重复行/注入 0.8 真值或非有限分数、错配最佳轮次、失败保留
旧结果及输入哈希不变。真实性能只有在 `data/` 官方表与 A 的完整 `val.csv` 均
交接后复跑通过才算验证；缺任一文件时标「完整验证集联调待验」，不能把合成数据
或试跑 8 条当作完整模型成绩。

## 本人能讲清

- **为什么显示两位小数前就要作判断？** 判定使用原值 `p >= 0.50`；0.4999 显示成
  0.50 但实际未达门槛，先格式化会把阴性误判成阳性。
- **为什么验证集上最好的成绩还不能当最终测试成绩？** 最佳轮次和阈值是在验证集
  上选择/比较的，验证集已被用来做模型选择；最终测试集封存且未参与选模，才能提供
  独立评估，验证集最好成绩不代表最终测试表现，也不能证明临床有效。
