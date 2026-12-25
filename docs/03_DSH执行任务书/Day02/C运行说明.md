# Day02 C 运行说明 · 预测表核对与固定门槛评分

本说明只覆盖 Day02 的小规模验证流程：读入 A 导出的 8 条验证预测表，独立核对
编号和五列真值，再用固定门槛 0.50 计算各类、macro 与 micro 指标。不涉及阈值搜索、
正式测试集或完整模型训练。

## 输入与环境

- 项目独立 Python 3.12 环境（仓库根目录的 `.venv` 即可）。先安装两份清单：

```powershell
python -m pip install -r requirements/data.txt -r requirements/evaluation.txt
python -m pip check
python -m pytest tests -q -rs
```

- 官方表：`data/ptbxl_database.csv`、`data/scp_statements.csv`。参考编号和真值由
  `src/data.py` 的校验与标签映射独立构造，不读取 A 的预测文件，也不读取真实波形。
  只取 fold 9 中按数值型 `ecg_id` 升序的前 8 条有效记录（排除五列全零）。
- A 的预测表：本地 `artifacts/day02/cnn/val.csv`，UTF-8、逗号分隔、无额外索引列、
  8 行数据，表头逐字为：

```text
ecg_id,y_NORM,y_MI,y_STTC,y_CD,y_HYP,p_NORM,p_MI,p_STTC,p_CD,p_HYP
```

- 收到 A 的文件后，先向 A 核对该文件的 SHA256 和生成版本（提交号），再用下面的命令
  独立核对：

```powershell
Get-FileHash artifacts/day02/cnn/val.csv -Algorithm SHA256
```

  校验值或生成版本对不上时，请 A 重新导出，不在本地修改 A 的文件。

## 运行命令

在仓库根目录、已激活项目环境后执行：

```powershell
python evaluate.py --smoke --split val --model cnn --data-root data --predictions artifacts/day02/cnn/val.csv
```

只接受 `--smoke`、`split=val`、`model=cnn`。成功时输出汇总并写到
`artifacts/day02/cnn/metrics.json`；结果只含汇总，不含逐条编号、真值或预测。
命令还会打印输入预测表的 SHA256 供记录。不要提交 `artifacts/` 下的文件。

## 校验与失败行为

预测表先核对表头、列数、必填值、整数编号和重复编号，再转换真值与分数：

- 拒绝空文件、只有表头、缺列、多列、重复列、列顺序错误、行内列数不符、空单元格。
- 编号必须是整数；拒绝小数、非数字和重复编号；缺行、多行或编号集合与参考不一致时
  拒绝评分，不按行号配对，也不自动取交集、补行或覆盖。
- 真值只接受 0/1（如 0.8 不会被截断成 0）；拒绝 NaN、Inf、越界分数。
- 预测表的五列真值必须与独立参考逐位一致；任何一位不同都拒绝评分。
- 输入缺失或校验失败时返回非零退出码并提示失败，不更新已有的 `metrics.json`，
  也不会改回模拟题。不得把失败或待验写成通过。

`metrics.json` 沿用 `val → cnn → fixed → 标签名或 macro、micro` 四级结构，保留
`score_labels` 的全部字段。每类四个计数之和为 8，micro 四个计数之和为 40。
某类只有一种真值时，AUROC、AUPRC 为 JSON `null`；macro 的 `valid_ranking_labels`
给出有效排序类别数，micro 展平后单独判断是否可计算。Precision、Recall、F1 沿用
零除记 0 的约定。标准 JSON 写出前用 `allow_nan=False` 自检。

## 已本地验证的范围

`tests/test_evaluation.py` 覆盖：四条模拟题按 1–4 临时编号读表并反序预测仍得到
固定门槛的 micro 5/0/14/1、micro F1=10/11、macro F1=14/15、STTC F1=2/3、
AUROC=0.875、AUPRC=11/12；示例门槛 STTC F1=0.800；打乱行序成绩不变；改一位真值、
替换编号、缺行、重复行均拒绝；各类非法表头、空值、非整数编号、非二值真值、NaN、
Inf、越界分数均拒绝；官方表构造独立参考只取 fold 9 前 8 条有效记录；命令行成功写
四级 JSON 且不改输入哈希，失败保留原结果且不留下临时文件。若本机尚无 `data/`
官方表或 A 的 `val.csv`，真实联调标为待验，不能编造成绩。

## 一句话说明

行数相同不代表批对了题：程序按编号而不是按行号对齐，并在评分前逐行核对真值；
某一类只出现一种真值时无法计算排序指标，因此 AUROC/AUPRC 留空并在 JSON 中记作 null。
