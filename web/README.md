# ECG Insight Web

Day01–Day05 B：模拟界面、真实记录读取、本地 CNN 推理、验证集四组对照与正式测试只读视图。

## 运行

在仓库根目录准备 Python 3.12 环境和 `data/` 下的真实 PTB-XL 文件（真实数据不提交）。Day05 的完整 Python 环境使用根目录三份清单：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/data.txt -r requirements/evaluation.txt -r requirements/training.txt
.\.venv\Scripts\python.exe -m pip check
```

Day03 起本地服务启动时会导入模型推理模块（默认浏览模式也会），需要本机可用的 CPU 版 PyTorch。Day04/05 结果页读取 C 的汇总包，不需要加权权重。模型权重、配置、标准化文件、正式测试汇总和测试波形不提交仓库。

在 `web/` 目录：

```powershell
npm ci
npm test
npm run build
```

回到仓库根目录启动同一份本地服务（同时提供 API 和 `web/dist/` 静态文件）：

```powershell
# 默认浏览：只读训练记录，不启用推理
.\.venv\Scripts\python.exe app.py --data-root data --port 8000

# 试跑模型
.\.venv\Scripts\python.exe app.py --data-root data --port 8000 --model-run smoke

# 完整模型
.\.venv\Scripts\python.exe app.py --data-root data --port 8000 --model-run full
```

访问 `http://127.0.0.1:8000/`。服务只监听 `127.0.0.1`，静态文件只从 `web/dist/` 读取。

- `npm run dev` 只启动 Vite 前端，不提供 `/api`；需要看真实模式或结果页时用 `app.py`。
- `npm test` 用 Node 24 内置测试运行器执行 `tests/waveform.test.ts` 与 `tests/evaluation.test.ts`，没有新增测试框架依赖。
- `npm ci`、`npm test`、`npm run build` 均使用现有锁文件和依赖。

## 运行模式与固定目录

| 启动方式 | 页面记录 | 模型目录 | 说明 |
| --- | --- | --- | --- |
| 不传 `--model-run` | 训练记录 `[1, 2]` | 不启用 | 保留 Day02 的默认浏览入口 |
| `--model-run smoke` | 验证记录 `[8, 10]` | `artifacts/day02/cnn/smoke.pt` | 样本页显示“试跑模型 · 仅验证流程” |
| `--model-run full` | 验证记录 `[8, 10]` | `artifacts/cnn/best.pt` | 样本页显示“完整模型 · CNN” |

- 推理模式下编号锁定为 fold 9 中按数值 `ecg_id` 升序的前两条有效记录，接口和页面都不接受客户端指定其他编号。
- 样本页的推理服务只从启动时选定的固定目录读取 `config.json`、`normalization.json` 和权重文件；不接收客户端提供的权重路径，运行时不读取 `val.csv`。
- 实验结果页读取 `artifacts/day04/` 下的 `metrics.json`、`thresholds.json`、`manifest.json`；正式测试页再读取 `artifacts/day05/results/` 下的 `metrics.json`、`manifest.json`，门槛继续使用 `artifacts/day04/thresholds.json`。
- 数据缺失、模型文件缺失、配置/标签/导联顺序不符、权重不可用或汇总校验失败时，接口返回失败状态，页面显示原因和重试，不生成或伪造分数，也不自动回退到模拟数据。
- 切到模拟演示或从模拟演示切回真实模式时，页面会回到样本页；样本页继续支持 Day03 的真实普通模型固定 `0.50` 和手动模拟，加权模型只在实验结果的四组对照中展示。

## 数据来源与切换

- 顶部数据来源位置是紧凑的 `真实记录 / 模拟演示` 切换，**默认真实记录**；切换来源时页面回到样本分析，避免把一个来源的结果留在另一个来源的页面。
- 真实浏览模式的记录由 `app.py` 从两张 CSV 计算，不硬编码；推理模式改用上述验证编号。
- 模拟演示只有用户主动切换后才进入，保留原四题、两页、门槛、STTC 漏报/误报/F1 汇总及对比交互；切回真实模式时不会残留模拟分数。
- “实验结果”页签可进入真实验证集对照页；旧“实验结果未接入”和“整组结果待接入”提示已移除。
- 正式测试汇总只用于只读展示，不进入样本选择或模拟入口；样本分析始终是验证集样本。

## 实验结果页

- 页首显示“实验结果”，标题旁有“验证集 / 正式测试集”切换；默认保留验证集。验证集徽标为 2,146 条，正式测试集徽标为 2,158 条。
- 验证集说明“类别门槛也在这 2,146 条验证记录上选择”；正式测试页说明“类别门槛来自验证集（2,146 条）”、展示独立测试集 2,158 条的四组汇总，并说明测试集未重新选择门槛。
- 默认类别为 HYP，可切换 NORM、MI、STTC、CD、HYP；默认对照为“普通模型换门槛”（A1→A2），还可切换“加权模型换门槛”（B1→B2）和“固定 0.50 换训练方式”（A1→B1）。
- 主对照写明两边实验、训练方式和真实门槛，用上下两行显示漏报和误报的原数、现数、共用刻度的条形和带正负号的净变化；差值为 0 时显示“持平”。页面不把净差说成逐条纠正数。
- 四组表默认展示 Macro-F1、Macro-AUROC、Macro-AUPRC，以及所选类别的召回率、FN、FP；当前参与比较的两行有“对照”文字和底色标记。
- 每行可展开，查看五类、macro 和 micro 的 AUROC、AUPRC、Precision、Recall、F1，以及可用的 TP/FP/TN/FN。验证集明细写 2,146 条 / 10,730 次判断，正式测试集写 2,158 条 / 10,790 次判断；表格内部可横向滚动，390px 页面没有整页横向溢出，对照和条形改为纵向排列。
- 切换集合时先清空旧结果并显示加载状态；请求迟到不会覆盖新集合。正式测试页仍可切回验证页。
- 汇总缺失或校验失败时清空结果区并允许重试：验证页显示“验证结果尚未就绪”，测试页在缺少包时显示“正式测试结果待导入”，错包时显示“正式测试结果校验失败”。都不会回退到模拟数据或把验证结果当测试结果。
- 正式测试页只读；页面没有测试样本选择、门槛编辑或上传入口。

## 本地 API

- `GET /api/samples` → 浏览模式 `{ "source": "ptbxl", "ids": [1, 2] }`；推理模式 `{ "source": "ptbxl", "ids": [8, 10] }`
- `GET /api/samples/{id}` → `{ "source": "ptbxl", "ecg_id": 8, "fs": 100, "unit": "mV", "leads": [...], "signal": [...], "labels": [...], "y": [...] }`
  - `signal` 为 12 行 × 1000 个有限数，原始 mV 数组。
  - `labels` 固定五类 `NORM, MI, STTC, CD, HYP`；`y` 为对应五位 0/1 真值。
  - 不返回患者号、原始诊断文本或预测分数。
- `GET /api/model` →
  - 浏览模式：`{ "mode": "browse", "model": "cnn", "run": null, "available": false }`
  - 推理模式：`{ "mode": "inference", "model": "cnn", "run": "smoke" | "full", "available": true | false }`
- `POST /api/predict`，请求体只能是 JSON `{ "ecg_id": 8 }`：
  - 成功：`{ "ecg_id": 8, "model_id": "cnn", "run": "smoke", "labels": [...], "p": [五位原值分数], "thresholds": [0.5, 0.5, 0.5, 0.5, 0.5] }`
  - 不返回 `y`、患者信息、权重路径或客户端可改的门槛。
  - 非法 JSON/额外字段/非整数编号返回 400；编号不在当前列表返回 404；未启用模型、模型不可用或真实样本不可用返回 503；其他内部错误返回 500。
- `GET /api/metrics` → 验证集 `{ "metrics": {...}, "thresholds": {...}, "manifest": {...} }`；无参数默认验证集，`?split=val` 等价，`?split=test` 返回正式测试集。
  - 验证集：顶层 `metrics.val`；门槛文件 `split=val`；清单 split 为 `val`、样本数 2,146；清单 sha256 键为两个 JSON 和十个模型文件。服务端核对两个 JSON 文件哈希、五类顺序、`cnn`/`cnn_weighted`、`fixed`/`tuned`、每类四格和 2,146、micro 和 10,730，以及数值范围。
  - 正式测试集：`metrics.test`、测试清单 `manifest.split=test`、样本数 2,158；测试 `manifest` 字段为 `split`、`sample_count`、`labels`、`freeze_sha256`、`sha256`、`inference_sha256`。`sha256` 恰为 `metrics.json` 和 `thresholds.json` 两个键；`freeze_sha256` 必须等于 Day04 固定清单哈希；`thresholds.json` 必须仍是 `split=val` 的原冻结门槛；每类计数和 2,158、micro 计数和 10,790。
  - 只校验汇总，不要求本机存在模型文件，也不读取逐条预测；不重算门槛。
  - 未知/重复/空 `split` 或额外查询参数返回 400 `{"error":"未知的数据集合"}`；验证集缺失返回 503 `{"error":"验证结果尚未就绪"}`，测试缺失返回 503 `{"error":"正式测试结果尚未就绪"}`；校验失败分别返回 `验证结果校验失败` / `正式测试结果校验失败`；错误不包含本机路径。
  - 前端同样核对 `val`/`test`、2,146/2,158、10,730/10,790、清单字段、冻结哈希与两项测试 JSON 哈希，切换请求路径为 `/api/metrics`（验证）和 `/api/metrics?split=test`（测试）。
- 选择规则复用 `src/data.py` 的读表、数据库校验、SCP 标签映射和 `load_sample`；`src/inference.py` 负责严格加载模型、只标准化一次、CPU 推理并校验输入/输出；`src/results.py` 只读并校验验证/测试汇总。

## 真实记录与推理显示

- 左侧保留深色波形区、12 导联、2/4/10 秒窗口和拖动；主图、10 秒概览、缩略图都读取接口返回的同一组 mV 数组。
- 主图、概览和缩略图使用整条记录的同一个显示缩放（按记录最大绝对值计算），不使用训练集标准化，也不调用合成波形函数。
- 右侧保留记录选择、`数据集标注` 和真实推理面板；推理模式还显示 `模型预测`、固定门槛、五行分数条与判定。
- 真实推理使用完整 12 导联与 10 秒波形；只切换导联或时间窗不会改变同一记录的分数，页面有明确说明。
- 首次点击“开始分析”前不显示预测分数、判定或模型预测标签；加载中禁用按钮并清空旧结果。
- 换记录、切回浏览器来源或重新分析时，通过请求序号和 `AbortController` 清理旧请求；旧响应晚到不会覆盖新记录。
- 缺权重、标签错序、配置错误或真实样本缺失时显示原因和重试，不生成虚假分数。
- 模拟模式继续使用确定性合成波形，保留“合成示意”、教学演示提示和原两页交互。

## Day05 B 自测记录

- `python -m pytest tests -q -rs`：**415 项通过**，0 失败，0 跳过；其中 `tests/test_results.py` 29 项、`tests/test_app.py` 50 项。原有 398 项全部保留。
- `npm test`：**23 项通过**，0 失败，0 跳过；`npm run build`：通过。依赖复用现有锁文件和已安装环境，未修改 `package-lock.json`。
- 实际启动 `python app.py --data-root data --port 8000 --model-run full`：使用已核验的普通模型包启动，`/api/model` 为 `inference/full` 且 `available:true`。`Day04_B_Web.zip`（`ea89db54…`）和 C 的 `Day05_C_to_B.zip`（`46c25358…`）已解压并核验，`artifacts/day05/results/` 下有 C 的 `metrics.json`（`9db6269d…`）和 `manifest.json`（`547a36c1…`）。
  - 真实 `/api/metrics` 和 `/api/metrics?split=test` 都返回 200；未知集合返回 400；测试包缺失/篡改时的 503 行为仍由自动测试覆盖。
- Edge 无头浏览器真实验证：1366×768 的验证页（默认 HYP、A1→A2）显示漏报净减少 72 条、误报净增加 103 条，门槛 0.50→0.23；验证页样本 #8（普通 CNN、固定 0.50）真实标注 MI、模型预测 NORM，NORM 0.90 为误报、MI 0.06 为漏报。
- Edge 无头浏览器用 C 的真实测试汇总在 1366×768 和 390×844 验证：默认验证页 → 正式测试页 → 五类切换和三种对照 → 四组表格展开 → 返回样本。测试页显示 2,158 条、门槛来自验证集、明细 10,790 次判断。
  - 真实测试 HYP：A1→A2 门槛 0.50→0.23，漏报 184→107（−77），误报 37→153（+116），召回率 0.297710→0.591603；MI 的 FN 243→185、FP 101→176。四组 HYP 的 FN/FP 也由页面与 C 的 JSON 对齐。
  - 真实测试四组 Macro-F1：A1 0.654711、A2 0.698876、B1 0.684443、B2 0.701975。验证集第一是 A2、正式测试第一是 B2；四组测试 Macro-F1 均略低于验证集，四组全部保留。
- 错误、迟到和来源隔离的注入路径仍使用仓库外人工测试包验证：缺少测试包时显示“正式测试结果待导入”、恢复后重试成功；修改测试指标字节后显示“正式测试结果校验失败”、恢复后重试成功；旧请求迟到不覆盖切回后的验证页；测试成功页切到模拟演示和真实记录时，不把测试数据混入模拟入口。真实 C 包的成功流程另行在上一条验证。
- 测试页在 390px 下无整页横向溢出，表格只在内部横向滚动；控件和条形纵向排列。浏览器无 console error。
- 详情截图和浏览器报告在 `deliverables/day05-b/`；B 材料在 `artifacts/day05/materials/B/`，不进入 Git。真实 C 包报告为 `browser-report-real.json`，人工包的竞态/错误报告为 `browser-report.json`。

## Day05 当前交接状态

- 普通模型和 Day04 三份 JSON 来自 `Day04_B_Web.zip`；压缩包 SHA256 和 Day04 清单固定哈希均已核对，三份普通模型文件哈希与清单一致。当前 DSH 工作区已解压到 `artifacts/`。
- C 的 `Day05_C_to_B.zip` 已到达并接入；测试页、PPT 第 7–8 页和测试结果截图已经使用真实测试汇总。C 的脱敏测试案例还没有随两文件汇总包交接，PPT 第 9 页仍使用真实验证集样本 #8，不能把它当作测试案例。
- A 的 Day05 正式统计/分布/共现素材和训练-验证曲线尚未交接；PPT 第 3–4 页使用官方两张 CSV 的临时描述统计，第 5–6 页用真实 Day04 验证汇总代替曲线，并已在页脚标注待 A 复核。
- PPT 初稿：`artifacts/day05/materials/B/02_汇报PPT_初稿.pptx`；三张真实截图在 `artifacts/day05/materials/B/screenshots/`，点击顺序在 `演示步骤.md`。第 7–8 页已用真实测试数字，第 9 页的真实测试案例待 C 补发。
- A 的 Day05 统计/分布/共现与训练-验证曲线到位后，复核第 3–6 页，并与 C 的报告统一后再定稿和录屏。
