# C · 在第二台电脑重现成绩，完成课程报告

[总览](README.md) · [文件与数字核对](交接与验收.md)

## 复制给 DSH

```text
我负责 C，只做 Day06。先检查 git status -sb、git remote -v、git log -1 --oneline 和 git merge-base --is-ancestor 8f96eaa HEAD 的退出码。应为 Zyvven/ECG-insight 最新 main 建立的 feat/day06-report，含 Day06 文档。异常或有未知改动先只读检查并告诉我，不重置。
先读 docs/03_DSH执行任务书/项目认知.md、同目录 DSH通用执行规范.md、docs/04_技术开发规范/README.md，再读 docs/03_DSH执行任务书/Day06/ 下 README.md、交接与验收.md 和 C.md。不要递归执行这段指令。
先提醒我私下把 Day06_B_slides.zip 发给 B。按 C.md 检查隔离目录和测试数据，在第二台机器用冻结权重独立推理和评分。等待数据时整理现有 Word 初稿，最后核验课件、复现说明和交付清单。
连续完成岗位工作。保留原件，不改冻结模型、阈值和原始成绩，不依测试结果选方案。先查缓存，下载每 30 秒核对进展，连续 60 秒不动或单个依赖预计或已用 3 分钟，立即在本会话提醒我。缺文件、权限或两种办法均无进展时及时说明，继续不受阻的工作。
最后列出修改范围、实际命令、结果及跳过原因、私下交接文件和哈希、还缺什么，用一句话说明今天的发现。未经我明确授权不提交、不推送、不合并、不外发。不要开始 Day07。
```

## 先把已准备好的资料用起来

B 的课件包已在 `artifacts/day06/handoff/`，见[交接清单](交接与验收.md)。本机的 `artifacts/day06/materials/verified/` 还有由现有日志复绘的图。报告源件是 `artifacts/day05/materials/C/01_实验报告_初稿.docx`，另存到 `artifacts/day06/materials/C/01_实验报告_复核版.docx`。不得覆盖原稿。

## 第二台机器怎么跑

这次由 C 在不同于 A 的电脑上复跑。A 本机原先生成的表只作最后的核对基准。不要把原预测表放入复跑目录。项目环境沿用三份锁定清单和 Python 3.12.x，先看 `python -m pip check` 或 `uv pip check`。数据等待期间做下面的 Word 工作。

**本机已准备好独立复跑环境**。根目录原评分环境缺 torch。以下代码块中的 `python` 优先使用 `artifacts/day06/recheck/.venv/Scripts/python.exe`，可在 PowerShell 先执行 `. .\artifacts\day06\recheck\.venv\Scripts\Activate.ps1`，若无法激活直接用完整解释器路径。运行 `uv pip check --python artifacts/day06/recheck/.venv/Scripts/python.exe` 确认环境，无需重新下载 torch。改 Word 时使用原有文档工具。

1. 本机已在 `artifacts/day06/recheck/artifacts/` 准备两个模型各五个文件和 Day04 的三个 JSON。先确认新目录下没有旧 day05 输出。缺件从已核对版本补齐，重新运行选新目录。不要改根目录的原文件。
2. 先执行下面两条，确认冻结清单通过、数据清单只针对 fold 10。上次本机只有官方两张 CSV，缺 2,158 对波形。先查本地缓存或已有官方目录。缺失时仅用项目现有脚本补齐，给第二条命令加 `--download --workers 4`，保留已完成文件。遵守[下载提醒规则](../DSH通用执行规范.md#下载卡住要主动提醒)，能继续的批量下载后台进行。不要取 500 Hz 或全库。

```powershell
python -c "from src.frozen_inference import verify_freeze_manifest as verify; verify('artifacts/day06/recheck/artifacts'); print('freeze OK')"
python fetch_data.py --split test --data-root data --manifest artifacts/day06/recheck/check.json
```

3. 确认 2,158 条全部就绪，再依次执行，任一步失败就停该路径。复现只读原方案，不改选模、分数、标签、病例抽取或门槛。

```powershell
python predict_test_set.py --data-root data --artifacts-root artifacts/day06/recheck/artifacts
python evaluate.py --split test --data-root data --artifacts-root artifacts/day06/recheck/artifacts
python -m pytest tests -q -rs
```

4. 对照 `artifacts/day05/` 和 `artifacts/day06/recheck/artifacts/day05/`。两张表分别按数值编号对齐，核对 2,158 行、真值与预测分数，记录最大绝对差和四组判定变化数。对照两份 `results/metrics.json`，核对每类 TP、FP、TN、FN，五项指标及 macro、micro 共 140 项，记录最大差。记录设备、版本、耗时和跳过项。存在差异就说明是否改变判定、计数或展示精度，保留双方原件交负责人核查，不为了对齐改数。只有复评旧表时写“已复评，独立推理待验”。

## 报告从初稿改到哪里

- **先删旧状态**。初稿已写测试结果，开头还写“待 A 交接”。全文搜索“待、占位、初稿、交接、未填”。已确认的三人署名、分工和 A 训练环境填入私下文稿。缺班级学号等信息单列给本人核实，不编造。
- **正文目标 8–9 页**，以课程要求的 6–10 页为界，封面、参考文献、附录另计。摘要关键词、背景、数据筛选与患者隔离、按训练统计标准化、CNN、损失、选模与阈值、环境、四组结果、案例、局限和引用都要有。用 A 的图说明少数类、标签共现和学习曲线，图要有单位、图注、可读图例。设备信息按训练机与复跑机分开写。
- **正文讲选择的代价**。按[共同表](交接与验收.md)核对四组。交代宏平均先按类算再平均，微平均汇总标签判断。AUPRC 用 PR 曲线梯形面积。正文讲清结果和限制，附录给出五类与 macro、micro 的 AUROC、AUPRC、精确率、召回率、F1 以及完整表。A2 为预先确定的主分析，保留五张二分类混淆矩阵和原五个错误案例。注明参考答案、预测分数、门槛、错在哪里，补充同一条记录换规则后的实际变化，不凑故事或猜病因。五例详表可放附录，正文重点讲一例。若展示波形，只有本地真值、编号与原信号核对一致才使用，去掉个人信息。
- **校对**。检查真实引用、图号、单位和页码，打开并打印预览或导出 PDF 逐页查看，表格别断在中间。把对应章节交 A 复核，收到 B 的课件后核对三个载体的数据与术语。演示截图只在私下作业中使用。汇报约 7–8 分钟，定稿前不录制。

## 写给下一位运行者

公开提交 `docs/06_成果与验收/交付检查.md`，必要时在根 README 加入已验证的运行路径和 A、B 说明的链接。引用同伴尚未合并文档时等合并后再补链接。可加只读的本地差异检查脚本 `tools/compare_recheck.py` 与 `tests/test_compare_recheck.py`，遇到缺表、错号、真值差异或非有限值不能给出成功结论。勿改算法、依赖或同伴文件。

列出课程包的报告、PPT、项目代码、权重和归一化、阈值、依赖、数据获取命令、后续视频位置。明确哪些运行入口还需要原始数据，不能直接拿 GitHub ZIP 交作业。保留项目相对路径。无额外数据就注明。今天只列清单和检查缺件。不得发布实名材料、正式压缩包或代为提交课程平台。

**本人要会讲**　为什么同一套预测表能得到两组成绩？为什么复算旧表和在另一台机器加载权重推理是两种检查？
