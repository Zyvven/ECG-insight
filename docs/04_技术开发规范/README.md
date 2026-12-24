# 开发规范与验收约定

[项目首页](../../README.md) · [协作流程](../../CONTRIBUTING.md) · [任务卡](../03_DSH执行任务书/README.md)

第一天已合并数据统计、模拟交互和完整评分。第二天只在 `artifacts/day02/` 做小规模验证，正式实验目录留待后续。以下包含后续拟实现的接口，当前任务以[当天任务书](../03_DSH执行任务书/README.md)为准。

## 共享环境与合装验收

- 已在 Windows、Python 3.12.4 联测。小组采用 Python 3.12.x 的独立环境，NumPy 2.5.5 需要 Python 3.12 或更高版本。A、C 统一 NumPy 2.5.5 和 pytest 9.2.0。
- A 沿用 pandas 3.1.2、WFDB 6.3.0，C 沿用 scikit-learn 1.9.0。B 沿用 web/package-lock.json，在 web/ 下用 npm ci 和 npm run build。未来引入训练或后端依赖时单独验证兼容性。
- 后续任务书明确依赖来源、哪些允许改动、哪些按共享版本锁定。各人不要按本机全局包单独修改共用版本。
- 负责人在同时包含 A、C 文件的隔离审阅副本中，用全新环境一次安装两份清单，记录版本、测试结果和跳过数。组员无需为了这一步合并分支。

```powershell
python -m pip install -r requirements/data.txt -r requirements/evaluation.txt
python -m pip check
python -m pytest tests -q -rs
```

## 协作

按 [DSH 通用执行规范](../03_DSH执行任务书/DSH通用执行规范.md)连续执行。卡住时立即说明问题、尝试和影响。能独立验证的部分继续做，日常验收以 PR 为准。

- 每人从已合并的 main 新建当天分支，名称见[第二天开工说明](../03_DSH执行任务书/Day02/README.md)。基于 main 提交合并请求，先列出改动、运行命令、验证结果和已知问题，再由另一人复核。
- 共享接口如需修改，由本人先联系负责人和受影响的成员，不能擅自改变标签顺序、编号、输入形状或指标定义。代码用相对路径和配置，禁止写死某台电脑的盘符。
- 本地 data/ 放官方数据，artifacts/ 放训练与评估产物。权重和配置按[归档约定](../06_成果与验收/README.md)共享，核对文件清单与校验值。禁止上传原始波形、逐条预测、凭据和环境目录。课程提交包另行组装。
- DSH 只负责本角色范围。用小样本和短日志调试，不把整份真实数据放进模型上下文。未经本人许可不要推送、合并、联系他人或开启长时训练。

## A → C、B　数据和模型

- PTB-XL v1.0.3，读取 ptbxl_database.csv、scp_statements.csv 和 records100/。按 ecg_id 对齐，安全解析 scp_codes，取 diagnostic=1 的代码映射到 diagnostic_class 后去重。按代码存在性映射，不按 likelihood 过滤。全零记录统计后排除，报告处理前后人数和记录数。
- 标签顺序固定为 NORM、MI、STTC、CD、HYP。样本为 float32 [12,1000]，导联顺序来自文件头且全库一致，波形展示用原始物理单位。训练集逐导联拟合标准化参数，推理复用同一参数且只变换一次。
- strat_fold 1–8 训练、9 验证、10 测试。程序检查三个集合的患者交集为空，训练集计算加权损失的 pos_weight。保证网络结构、划分、种子、训练预算和选模规则一致，验证集 Macro-AUROC 选权重。
- src/data.py 的 load_sample(ecg_id) 返回原始波形、导联名和五维真值。src/model.py 的 predict(ecg_id, model_id) 返回五个 sigmoid 分数。model_id 取 cnn 或 cnn_weighted。训练阶段用 logits 和 BCEWithLogitsLoss。
- 每个模型的 `artifacts/<model_id>/` 下存放 best.pt、config.json、normalization.json、val.csv。预测表固定列 ecg_id、y_NORM 到 y_HYP、p_NORM 到 p_HYP，均按约定顺序。每条记录仅一行，禁止按行号猜测对齐。

## C → B　评估

- src/metrics.py 输出各模型 thresholds.json、metrics.json 和错误案例索引。每类在验证集 0.01 至 0.99、步长 0.01 的网格上最大化 F1，并列时选最接近 0.5、再选较大值。统一用分数 ≥ 阈值判阳性。测试前锁定配置、权重和阈值。
- 每类与 macro、micro 均报告 AUROC、AUPRC、Precision、Recall、F1。AUPRC 用 PR 曲线按召回率积分的梯形面积，标明口径。宏平均先逐类计算再平均，微平均展开全部标签计算。零除规则和不可计算情况要写明。
- metrics.json 按 split、model_id、rule、label 四级组织，rule 为 fixed 或 tuned，label 为五类或 macro、micro。叶子字段 auroc、auprc、precision、recall、f1。每类另存 tp、fp、tn、fn。加入同一模型切换规则后 AUROC 和 AUPRC 不变的测试。
- 正式测试只在方案冻结后执行。每类一张 2×2 混淆矩阵。至少五条不同错误记录（条件允许时），记录编号、标签、模型分数、判断、漏报或误报。选例不改变阈值。

## B　页面与本地接口

B 负责 web/、app.py 和本地 API。页面调用同一套读取、预测、评估模块，不另写模型或重新计算阈值。建议 GET /api/samples、GET /api/samples/{id}、POST /api/predict、GET /api/metrics。开发期测试夹具标明模拟，正式构建不包含模拟回退。默认仅监听 127.0.0.1。

## 交付前需要跑通的命令

在准备好数据和 Python 环境后，以下为目标入口，交付时以实测 README 为准。

1. python prepare.py 生成划分与统计。
2. python train.py --model cnn 和 python train.py --model cnn_weighted 分别训练。
3. python evaluate.py --split val 选择并保存各自阈值。
4. python evaluate.py --split test 仅读取已保存产物，重算结果，不训练或调参。
5. python app.py 启动本地平台。python -m pytest 运行测试。

第二台机器必须能跳过训练，用提交的权重和预处理参数完成测试。核对每类 TP/FP/TN/FN、主表和页面。另做一次小规模训练验证入口，记录软硬件、耗时和差异。
