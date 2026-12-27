# A · 用已经训练好的两个模型完成正式测试推理

**第一优先是把两张完整预测表交给 C。** 你负责让两个模型各做完同一套题。先别看哪个分高，也不用等图画完再交表。

## 复制给 DSH

按[总览](README.md)建好自己的分支，在项目根目录发下面整段。

```text
我负责 A，只做 Day05。先运行 git status -sb、git remote -v、git log -1 --oneline、git merge-base --is-ancestor f352967 HEAD 并检查退出码。应在 Zyvven/ECG-insight 的 feat/day05-inference，包含 Day04 冻结记录和 Day05 文档。分支不符或有来源不明的改动先只读检查，告诉我，不重置。
依次读 docs/03_DSH执行任务书/项目认知.md、docs/03_DSH执行任务书/DSH通用执行规范.md、docs/04_技术开发规范/README.md、docs/03_DSH执行任务书/Day05/README.md、同目录的交接与验收.md 和 A.md。只执行当天本岗位范围，不递归执行开工指令。页面里的新增命令是要实现的目标。
只负责测试文件准备、冻结模型推理、导出和数据方法素材。核验冻结清单后可先补下载有效 fold 10 文件。推理程序通过人工测试后才读取真实波形，给两个模型各做完整推理。先只查缺失，明确使用 --download 才联网。预测表齐了立即提示我私下交 C。不要搜索门槛、打分选优、改网页或评估代码。
四组方案已冻结。禁止重训、重选轮次、重新拟合标准化、重选门槛或依据测试成绩改方案。先查已有环境和缓存。下载每 30 秒检查进度，连续 60 秒无进展或单个依赖预计或实际达到 3 分钟，立即在本会话提醒我。别反复下载 torch。缺交接、版本不符、无进展或公共接口冲突时说明影响、已试办法和需要的帮助，继续其余独立工作。
按天连续做。交付实际命令、通过/失败/跳过数、未验项、交接路径、文件哈希和一句通俗解释。不编造结果，不覆盖旧成果，未经本人授权不提交、不推送、不合并、不外发。不要进入 Day06。
```

## 范围和先后顺序

可改 `fetch_data.py`、`tests/test_fetch_data.py`，新增 `predict_test_set.py`、`src/frozen_inference.py`、`tests/test_frozen_inference.py`、按需新增 `plot_training.py` 和本目录 `A运行说明.md`。复用 `src/data.py`、`src/model.py`、`train.py` 的读取、构建、标准化与预测函数，不改训练路径和共享依赖。不要把推理入口命名成会被 pytest 自动收集并运行的测试脚本。

### 1. 先查缺口，再补文件

当前 `fetch_data.py` 只管训练和验证。增加显式的 `--split test`，保留不带该参数时的原有行为。用两张官方 CSV，校验记录编号唯一、患者不跨集合。沿用 `split_ids(...)["test"]` 的有效编号规则，取官方 fold 10 且至少一个诊断超类阳性的 **2,158 条**。按原始编号升序，用 `filename_lr` 定位 100 Hz 的 .hea 与 .dat。不得补下载 500 Hz、重下已校验数据或把训练验证记录混进来。

```powershell
python fetch_data.py --split test --data-root data --manifest artifacts/data/day05_test.json
python fetch_data.py --split test --data-root data --manifest artifacts/data/day05_test.json --download --workers 4
```

第一条不联网。仅有缺失才执行第二条，复用已有校验、有限超时和重试，记录失败项，复查直至 2,158 对均可读。下载时可并行做人工单测和报告素材。文件损坏只能按原编号修复，缺一条也不能拿部分结果当全集。

### 2. 完整推理前先做小测试

- 依[交接与验收](交接与验收.md)核验冻结清单及 12 项文件。使用 `artifacts/cnn/` 和 `artifacts/cnn_weighted/`，只读。开工包 `Day05_A_freeze.zip` 只用来补全验证汇总、清单和门槛，不要拿它替代两套权重。
- 校验模型名称、运行模式、架构、标签和导联顺序、标准化参数、权重维度，拒绝两套目录对调。仅加载已核验的 state_dict，严格匹配。测试入口不依赖训练中间文件 `val_before_reload.csv`，也不需要训练集的波形。
- 人工测试覆盖默认下载范围不变、测试集独立清单、患者跨集合、少文件、错误标签或导联、哈希不符、模型错配、尾批、单次标准化与 sigmoid、非有限分数、第二份写出失败。单测不联网、不跑正式推理。

### 3. 运行正式命令并交表

```powershell
python -m pytest tests -q -rs
python predict_test_set.py --data-root data --artifacts-root artifacts
Get-FileHash -Algorithm SHA256 artifacts/day05/inference/*
```

1. 两套模型分别从同一批原始 mV 波形开始。每条形状 [12,1000]，按各自训练参数标准化一次。两个模型不串用已经变换的输入。沿用 CPU 8 线程、batch 64、eval 和禁梯度，保留尾批，输出五个单次 sigmoid 分数。
2. 按[约定表头](交接与验收.md)保留原精度，不取整、不加阈值列。检查两个 [2158,5] 数组、同一组编号和真值、无重复、分数有限且在 [0,1]。推理前后冻结文件哈希一致，完成全部校验后再成套发布，清单最后写。回滚失败保留备份并提示。
3. 私下交 C 两表和清单，附版本及包哈希。PR 写环境、命令、数据完整性、模型与文件校验结论、耗时、测试和待验项。不要贴样本编号、逐条预测、患者信息或真实波形。

### 4. 交接后补报告素材

放在 `artifacts/day05/materials/A/`，交给 B、C。提供可直接引用的方法段落、记录与患者数、有效标签统计和比例、多标签数、五类共现图、普通与加权模型训练曲线。分布图写清分母，曲线标最佳轮次，优先画同口径的验证损失和验证 Macro-AUROC。附真实软件硬件环境与耗时，说明加权损失和普通训练损失数值不可直接比较。优先使用已有工具，不临时改共享环境。

**自己要会讲**　为什么同一套预测分数能得到两套判断？为什么今天不能拿测试数据重新算均值和标准差？
