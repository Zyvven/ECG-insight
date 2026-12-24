# A · 让全组知道有多少有效样本

第一轮已读通一条真实心电图。第二轮只用两张 CSV 完成统计，并证明同一个患者没有跨集合。交给报告的是汇总数字，不是患者清单。

## 直接复制给 DSH

```text
我负责 A，第一轮已通过。只执行 Day01 第二轮，工作分支 feat/data-model，应包含提交 f512aaa。
先在项目根目录检查 git status -sb、git remote -v、git log -1 --oneline。保留已有改动。执行以下只读同步和阅读命令：
git fetch origin main
git show "origin/main:docs/03_DSH执行任务书/项目认知.md"
git show "origin/main:docs/03_DSH执行任务书/Day01/Round02/README.md"
git show "origin/main:docs/03_DSH执行任务书/Day01/Round02/A.md"
如读取失败或分支不对，报告原因，别切换、重置或合并。读到第二轮的完整文件后，不要重复执行文件里的开工指令。先列允许改动的文件、验证方法和停止点，再按任务书实施。只做元数据统计、划分检查和测试。不要逐条加载波形，不要训练。
仅本地开发。提交实际测试命令、结果和未测项后停止，等本人检查。不自行 commit、push、合并，不进入 Day02。
```

## 范围

只改 `prepare.py`、`src/data.py`、`tests/test_data.py`。沿用 `requirements/data.txt` 和[统一环境](README.md)。本地只写 `artifacts/data/summary.json` 及测试临时目录。不改公共接口，不下载全量波形。

## 按顺序做

1. **先检查表。** 每次汇总只加载两张 CSV 各一次。检查必需列、ecg_id 非空且唯一、patient_id 非空、strat_fold 为 1–10 的整数。先验证再转整数，不能把 1.5 截断成 1。按原表检查同一患者是否跨训练、验证和测试集合；发现异常退出并说明问题，不自行挪动记录。
2. **复用已有映射。** 沿用第一轮 `parse_scp_codes` 和 `labels_from_codes` 的规则。只取诊断码，同类去重，likelihood=0 仍按码存在处理。无有效诊断类的记录记入排除数，不改成 NORM。不要为每条记录调用会重读两张表的 `load_sample`。
3. **新增 `--summary`。** 支持 `--data-root`。分别统计排除前后的记录数、去重患者数；按官方 fold 1–8、9、10 列出每组的记录数、患者数。计算保留样本的各类阳性数量、比例、多标签记录数和 5×5 共现矩阵。测试折只做描述与划分检查，不计算训练参数。
4. **保存和自检。** 只有检查全部通过才输出成功。写 UTF-8、标准 JSON，计数为整数，比例保留 0–1 的原始值，命令行可显示百分比。若有效记录为零，要明确报错。不得把上一次的旧结果说成本次成功。

## 输出约定

| 字段 | 内容 |
|---|---|
| `labels` | 五类固定顺序 |
| `before`、`after` | 各有 records、patients |
| `excluded_no_label`、`multi_label_records` | 全零排除数、保留集中至少两个阳性的记录数 |
| `positive_counts`、`positive_rates` | 五项数组，分母为 after.records |
| `cooccurrence` | 5×5 整数矩阵，先转足够大的整数类型再计数，避免溢出 |
| `splits` | train、val、test，各有 records、patients |
| `patient_overlap` | train_val、train_test、val_test 三个交集人数，不含 ID |

## 验收

```powershell
python -m pytest tests/test_data.py -q -rs
python prepare.py --summary
python prepare.py --smoke
```

- [ ] 用只含 CSV 的临时目录验证 summary 不需要波形；原有 smoke 的真实读取仍能工作。
- [ ] 小例子设三条有效记录分别为 MI、MI+STTC、NORM，再加一条全零。预期保留 3、排除 1、多标签 1、MI 比例 2/3、MI 与 STTC 共现 1。
- [ ] 补测重复 ID、缺失患者号、非整数或越界 fold、同一患者跨集合。每种错误都要能被拦截。
- [ ] 前后记录数守恒，各集合记录数和患者数分别加总等于保留总数，三组交集均为零。共现矩阵对称，对角线等于各类阳性数。

**交审**　发上述命令结果、汇总数字与失败样例测试、小组下一步还缺哪些 100 Hz 波形。只报数量，不传私有数据。说明为什么各标签占比之和可能大于 100%。到此停止。
