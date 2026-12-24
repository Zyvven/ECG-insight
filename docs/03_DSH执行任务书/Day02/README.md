# Day02 · 12 月 25 日｜让一小批真实数据走通流程

**今天收工时，A 能让模型学一遍，关掉程序再打开还能给出同样的分数。B 能按编号显示真实心电图。C 能读入 A 的分数，核对答案并算出成绩。** 这次只检验程序能否配合。8 条验证记录太少，不能用来评价模型好坏。

| 岗位 | 阶段一 · 给组里看什么 | 阶段二 · 最终交什么 |
|---|---|---|
| [A 数据与训练](A.md) | 一批 8 条记录能更新模型，输出 8 行、每行 5 个数 | 小规模训练、权重重载、8 行验证预测和复现说明 |
| [B Web 与演示](B.md) | 本地接口能按编号读到一条真实波形 | 网页切换两条真实记录，模拟演示独立保留 |
| [C 评估与整合](C.md) | 用四条模拟题验证读表、对齐和手算结果 | 用 A 的验证表核对标签并生成指标，记录联调情况 |

## 先换分支，再复制岗位指令

第一天的三个 PR 已合并。**继续用原项目文件夹，不重新下载整个仓库。** 在项目根目录用 PowerShell 逐行执行。看见改动、报错或不认识的远端就停下保留现场，别重置、删文件或强推。

```powershell
git status -sb
git remote -v
git fetch origin
git switch main
git pull --ff-only origin main
git status -sb
```

确认工作区干净，仓库为 `Zyvven/ECG-insight`，本地 main 与 origin/main 一致，能看到本文件。**下面只执行自己那一行。** 已建过今天的分支就切回原分支，不重复创建。接着打开岗位页，复制开头的指令给 DSH。

| 岗位 | 首次建立今天的分支 | 推送后开新 PR |
|---|---|---|
| A | `git switch -c feat/day02-training` | [A 提交入口](https://github.com/Zyvven/ECG-insight/compare/main...feat/day02-training?expand=1) |
| B | `git switch -c feat/day02-web` | [B 提交入口](https://github.com/Zyvven/ECG-insight/compare/main...feat/day02-web?expand=1) |
| C | `git switch -c feat/day02-evaluation` | [C 提交入口](https://github.com/Zyvven/ECG-insight/compare/main...feat/day02-evaluation?expand=1) |

## 今天只集中验收一次

- **中途核对。** 第一阶段完成时在组内发一句“岗位 / 已跑通什么 / 输出形状或截图 / 还卡在哪里”。不需要中途开 PR。结果与约定一致就继续第二阶段，无需等全组回复。DSH 的阶段摘要由本人转发。
- **遇到分歧。** 若要改数据格式、共用依赖、划分或训练方案，先交最小复现和影响范围，等负责人确认再改受影响的部分。其他工作继续。缺数据、接口未就绪时先做隔离测试，明确哪些真实步骤还没跑。
- **收工交审。** 本人看过结果并能解释后，按[提交指南](../../../CONTRIBUTING.md)逐文件检查、提交、推送。每人开一个面向 main 的新 PR，返工沿用它。报告提交号、命令、通过/失败/跳过数、联调证据和未测项。预留时间给负责人在干净副本合装复测。本人未授权时 DSH 不自行提交、推送或合并。

## 三个人使用同一份约定

**环境。** Python 3.12.x 独立环境，先安装已有清单。以下命令均从仓库根目录、已激活的项目环境运行。不会激活时用 `.\.venv\Scripts\python.exe` 替换 `python`。也可用 uv 安装相同清单并执行 `uv pip check`。

```powershell
python -m pip install -r requirements/data.txt -r requirements/evaluation.txt
python -m pip check
python -m pytest tests -q -rs
```

保持 NumPy 2.5.5、pytest 9.2.0、pandas 3.1.2、WFDB 6.3.0、scikit-learn 1.9.0。仅 A 可新增独立训练依赖清单。B 沿用 Node 24 与 web 锁文件。没有真实文件时如实记下跳过项。前一天合装基线为 Python 71 项、Web 10 项。

**数据。** 从 [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) 获取 `ptbxl_database.csv` 和 `scp_statements.csv`，放到 `data/`。已有的先复用。A、B 用数据库 `filename_lr` 拼接 `.hea` 和 `.dat`，按官方目录保存在 data 下。C 只需要两张表。官方文件根地址为 `https://physionet.org/files/ptb-xl/1.0.3/`。只取需要的文件，勿递归下载整站。

1. 复用 `src/data.py`。先检查原表患者不跨集合，再映射并排除五列全零记录。按数值型 `ecg_id` 升序，分别取 fold 1–8 前 **32** 条训练、fold 9 前 **8** 条验证。B 用这 32 条中的前 **2** 条。先选编号再检查文件，缺失时按清单补齐，不跳到其他记录。今天不读 fold 10 波形、不打测试集分数。
2. 波形按文件头顺序，原始 mV、float32、`[12,1000]`。标签与分数顺序都是 `NORM, MI, STTC, CD, HYP`。编号是整数。标注只能为 0 或 1，分数必须为有限的 0–1 数值。按原值 `p >= 0.5` 判断。
3. **A → C** 只通过组内约定的私下渠道交接本地 `artifacts/day02/cnn/val.csv`，附提交号和文件 SHA256。C 保存在同一相对路径并核对校验值。UTF-8、逗号分隔、无额外索引列，一行一个编号，8 行数据。不要把逐行内容发进群聊、AI 上下文或公开 PR。表头逐字如下。

```text
ecg_id,y_NORM,y_MI,y_STTC,y_CD,y_HYP,p_NORM,p_MI,p_STTC,p_CD,p_HYP
```

```powershell
Get-FileHash artifacts/day02/cnn/val.csv -Algorithm SHA256
```

4. **A → B** 直接用已合并的 `load_sample(ecg_id, data_root="data")`，返回 `signal, leads, y`。B 本机读取，不等 A 的训练结束。真实波形只配真实标注，今天不展示模型分数。**C → B** 今日只核对四条模拟题，真实整体成绩以后再接。

## 当天算完成的条件

- [ ] A 在新进程重载后复算同一批验证记录，给出最大差值。B 切换两条真实记录并演示缺文件提示。C 核对 A 的 8 个编号、真值及总计 40 次判断。
- [ ] 负责人把三个提交放到同一个干净副本，合装清单，复跑 Python、Web 构建与测试，复核 A 导出和 C 读入的同一份表。真实联调缺一环就标为待验。
- [ ] 每人能用一句话解释自己负责的步骤。只提交可公开的源码、测试、依赖和运行说明。`data/`、`artifacts/`、权重、逐条预测和真实界面截图留在本地或组内。

今天不做全量训练、类别加权、阈值搜索或正式测试。后续目标见[技术规范](../../04_技术开发规范/README.md)，进展见[项目状态](../../05_项目进度管理/README.md)。
