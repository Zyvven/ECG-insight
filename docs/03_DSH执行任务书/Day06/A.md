# A · 把训练过程讲清楚，验证交付的权重能直接用

[总览](README.md) · [文件与数字核对](交接与验收.md)

## 复制给 DSH

```text
我负责 A，只做 Day06。先检查 git status -sb、git remote -v、git log -1 --oneline 和 git merge-base --is-ancestor 8f96eaa HEAD 的退出码。应为 Zyvven/ECG-insight 最新 main 建立的 feat/day06-reproduction，含 Day06 文档。异常或有未知改动先只读检查并告诉我，不重置。
先读 docs/03_DSH执行任务书/项目认知.md、同目录 DSH通用执行规范.md、docs/04_技术开发规范/README.md，再读 docs/03_DSH执行任务书/Day06/ 下 README.md、交接与验收.md 和 A.md。不要递归执行这段指令。
按 A.md 复用训练日志与已有图，整理训练损失及划分图，核对模型资料，在独立目录小规模试跑和重载，写出可照做的命令。用已有数据，不跑正式训练。
连续完成岗位工作。保留原件，不改冻结模型、阈值和原始成绩，不依测试结果选方案。先查缓存，下载每 30 秒核对进展，连续 60 秒不动或单个依赖预计或已用 3 分钟，立即在本会话提醒我。缺文件、权限或两种办法均无进展时及时说明，继续不受阻的工作。
最后列出修改范围、实际命令、结果及跳过原因、私下交接文件和哈希、还缺什么，用一句话说明今天的发现。未经我明确授权不提交、不推送、不合并、不外发。不要开始 Day07。
```

## 今天交什么

先给 B、C 足够写进课件的图和一句结论，再完成运行说明。B 已有由相同日志生成的验证曲线，不用等你画完才开工。

### 1. 检查数据和图

- 用 `python prepare.py --summary` 和现有 `plot_training.py` 复核 Day05 素材，指定新输出 `--out artifacts/day06/materials/A`。旧汇总若已存在先检查，避免覆盖原件。按集合给出记录数、患者数、五类阳性率，核对患者两两无交集。在 21,388 条有效记录里，标签数 1 至 4 的记录分别为 16,244、4,068、919、157 条。附五类分布、多标签数量、分组分布和共现热图，已有图合格就复用。共现只说明同时有标注。
- 从两套 `history.csv` 读取 12 轮记录。**现有 training_curves.png 左图是验证损失**，右图是验证 Macro-AUROC。补一张分开画的普通和加权训练损失图。横轴轮次，标清图例和数据集。两种训练损失定义不同，不比较绝对高低。最佳轮均为第 12 轮，依据验证 Macro-AUROC。检查标注不压线，中文无缺字。图旁给出一句普通同学能讲清的解读。
- 向 B、C 提供方法核对文字。原始 mV 波形先按训练集逐导联标准化一次，经过三层一维卷积块、全局平均池化、线性层，逐类 sigmoid。类别权重由训练集计数求得。记录训练机器的实际环境、耗时和数据来源，别把日志里写的硬件当作当前电脑的实测值。

### 2. 验证已有模型与训练入口

在项目根目录、已激活环境执行。首次试跑使用空目录。此前已有产物就另选新目录，后续命令一起改。**两条 smoke 命令只试入口**，不把试跑权重交给老师当正式模型。

```powershell
python -c "from src.frozen_inference import verify_freeze_manifest as verify; verify('artifacts'); print('freeze OK')"
python train.py --model cnn --smoke --data-root data --artifact-dir artifacts/day06/smoke
python train.py --model cnn --smoke --reload-only --data-root data --artifact-dir artifacts/day06/smoke
python -m pytest tests -q -rs
```

交付说明按两条路径写。第一条从已交付的两个模型目录各五个文件和 Day04 三份 JSON 起步，跳过训练，在空输出目录重做推理和评分，见 [C 的复跑步骤](C.md)。第二条讲如何另开目录从头训练，明确重新训练生成的新权重不能混入原冻结版本。提醒绘图依赖单独安装。交付包清单不收 .venv、原始数据或本机路径。

### 3. 验收与边界

可提交 `docs/06_成果与验收/模型与复现.md`，必要时补充 `plot_training.py` 和 `tests/test_plot_training.py`。改变画图代码时验证真实日志、缺轮次或列缺失、输出可读。勿改训练、推理、下载、评分、全局依赖和 B 的页面。图、日志、打包清单实物留在 `artifacts/day06/materials/A/`，私下交接。C 负责另一台机器的推理，A 的本机试跑不能代替这项。

**本人要会讲**　为什么曲线里验证损失会波动，却仍然可以用第 12 轮权重？
