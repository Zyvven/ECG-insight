# ECG Insight Web

Day01–Day04 B：模拟界面、真实记录读取、本地 CNN 推理与验证集四组对照。

## 运行

在仓库根目录准备 Python 3.12 环境和 `data/` 下的真实 PTB-XL 文件（真实数据不提交）。Day04 的完整 Python 环境使用根目录三份清单：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/data.txt -r requirements/evaluation.txt -r requirements/training.txt
.\.venv\Scripts\python.exe -m pip check
```

Day03 起本地服务启动时会导入模型推理模块（默认浏览模式也会），需要本机可用的 CPU 版 PyTorch；Day04 结果页读取 C 的汇总包，不需要加权权重。模型权重、配置、标准化文件和验证集汇总包不提交仓库。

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
- 实验结果页只读 `artifacts/day04/` 下的 `metrics.json`、`thresholds.json`、`manifest.json`，不读取逐条预测，不重新选择门槛。
- 数据缺失、模型文件缺失、配置/标签/导联顺序不符、权重不可用或汇总校验失败时，接口返回失败状态，页面显示原因和重试，不生成或伪造分数，也不自动回退到模拟数据。
- 切到模拟演示或从模拟演示切回真实模式时，页面会回到样本页；样本页继续支持 Day03 的真实普通模型固定 `0.50` 和手动模拟，加权模型只在实验结果的四组对照中展示。

## 数据来源与切换

- 顶部数据来源位置是紧凑的 `真实记录 / 模拟演示` 切换，**默认真实记录**；切换来源时页面回到样本分析，避免把一个来源的结果留在另一个来源的页面。
- 真实浏览模式的记录由 `app.py` 从两张 CSV 计算，不硬编码；推理模式改用上述验证编号。
- 模拟演示只有用户主动切换后才进入，保留原四题、两页、门槛、STTC 漏报/误报/F1 汇总及对比交互；切回真实模式时不会残留模拟分数。
- “实验结果”页签现在可进入真实验证集对照页；旧的“实验结果未接入”和“整组结果待接入”提示已移除。

## 实验结果页

- 页首显示“实验结果”和“验证集 · 2,146 条”，并说明类别门槛也在这 2,146 条验证记录上选择，结果不是最终测试成绩。
- 默认类别为 HYP，可切换 NORM、MI、STTC、CD、HYP；默认对照为“普通模型换门槛”（A1→A2），还可切换“加权模型换门槛”（B1→B2）和“固定 0.50 换训练方式”（A1→B1）。
- 主对照写明两边实验、训练方式和真实门槛，用上下两行显示漏报和误报的原数、现数、共用刻度的条形和带正负号的净变化；差值为 0 时显示“持平”。页面不把净差说成逐条纠正数。
- 四组表默认展示 Macro-F1、Macro-AUROC、Macro-AUPRC，以及所选类别的召回率、FN、FP；当前参与比较的两行有“对照”文字和底色标记。
- 每行可展开，查看五类、macro 和 micro 的 AUROC、AUPRC、Precision、Recall、F1，以及可用的 TP/FP/TN/FN。表格内部可横向滚动，390px 页面没有整页横向溢出，对照和条形改为纵向排列。
- 汇总缺失或校验失败时清空结果区，显示“验证结果尚未就绪”和重试按钮；页面不会回退到模拟成绩。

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
- `GET /api/metrics` → `{ "metrics": {...}, "thresholds": {...}, "manifest": {...} }`，三个键分别是 `artifacts/day04/` 下三个 JSON 的完整内容。
  - 服务端校验 `metrics.json` 与 `thresholds.json` 的 SHA256 与 `manifest.sha256` 一致；核对五类标签顺序、`cnn`/`cnn_weighted` 两个模型与 `fixed`/`tuned` 两个规则、`val` 切分、样本数 2,146、每类四格计数和为 2,146、micro 计数和为 10,730，以及指标和门槛的数值范围。
  - 只校验汇总包，不要求本机存在十个模型文件，也不读取逐条预测；不重算门槛。
  - 文件缺失返回 503 `{"error":"验证结果尚未就绪"}`；哈希、标签、模型、计数或数值不合法返回 503 `{"error":"验证结果校验失败"}`；错误不包含本机路径。
- 选择规则复用 `src/data.py` 的读表、数据库校验、SCP 标签映射和 `load_sample`；`src/inference.py` 负责严格加载模型、只标准化一次、CPU 推理并校验输入/输出；`src/results.py` 只读并校验 Day04 汇总。

## 真实记录与推理显示

- 左侧保留深色波形区、12 导联、2/4/10 秒窗口和拖动；主图、10 秒概览、缩略图都读取接口返回的同一组 mV 数组。
- 主图、概览和缩略图使用整条记录的同一个显示缩放（按记录最大绝对值计算），不使用训练集标准化，也不调用合成波形函数。
- 右侧保留记录选择、`数据集标注` 和真实推理面板；推理模式还显示 `模型预测`、固定门槛、五行分数条与判定。
- 真实推理使用完整 12 导联与 10 秒波形；只切换导联或时间窗不会改变同一记录的分数，页面有明确说明。
- 首次点击“开始分析”前不显示预测分数、判定或模型预测标签；加载中禁用按钮并清空旧结果。
- 换记录、切回浏览器来源或重新分析时，通过请求序号和 `AbortController` 清理旧请求；旧响应晚到不会覆盖新记录。
- 缺权重、标签错序、配置错误或真实样本缺失时显示原因和重试，不生成虚假分数。
- 模拟模式继续使用确定性合成波形，保留“合成示意”、教学演示提示和原两页交互。

## B 提交时的自测记录

- `python -m pytest tests -q -rs`：**316 项通过**，0 失败，0 跳过；其中 `tests/test_results.py` 17 项、`tests/test_app.py` 45 项。
- `npm test`：**20 项通过**，0 失败，0 跳过；`npm run build`：通过。依赖复用现有锁文件和已安装环境，未修改 `package-lock.json`。
- Edge 无头浏览器使用仓库外合成汇总夹具、默认浏览模式（未使用 A 权重）验证：
  - 1366×768 与 390×844：默认浏览模式样本页 → 实验结果 → 三种对照 → 五类切换 → 返回样本；主对照、阈值、原/现数量和净变化与夹具 JSON 一致。
  - 四组表格高亮、五类/macro/micro 展开明细与夹具数据核对；390px 下表格仅在内部横向滚动，整页无横向溢出，控件与两组条形纵向排列。
  - NORM 全零夹具显示“漏报持平，误报持平”，条形宽度均为 0，不产生非有限值；CD 对照显示持平。
  - 缺失汇总、哈希不符、重试成功；慢速第一次汇总请求在离开页面后不覆盖第二次结果。
  - 模拟演示与真实汇总分离；切换来源回到样本页，没有模拟数据混入真实汇总。
  - 浏览器无 console error。
- 实际启动 `python app.py --data-root data --port 8000 --model-run full` 可启动；当前 `/api/model` 为 inference/full、`available:false`，`/api/metrics` 返回 503（A 权重与 C 汇总均未到位）。
- 截图和浏览器报告保存在仓库外 `deliverables/day04-b/`，不进入 Git。

## 合并前的真实联调

B 提交后已补齐实际文件，以下两种方式均在 1366×768 和 390×844 下复核。先同步 main，按上文完成环境准备和前端构建。压缩包在项目根目录解压，确保文件路径只有一层 artifacts/。组内私下传递，不要上传 GitHub。

- 只展示实验结果时，解压 `Day04_C_to_B.zip`。运行 `python app.py`，选择「真实记录」和「实验结果」。仅用三份 JSON 即可查看全部对照，无需网页端重算或获取训练数据。
- 还要演示单条推理且本地没有普通模型时，改用 `Day04_B_Web.zip`，它已经包含相同的三份 JSON 和普通模型所需的三个文件。另备官方两张 CSV 和验证集前两条 100 Hz 波形，运行 `python app.py --model-run full`。已有同版普通模型时只需结果包。

真实四组表格、五个类别和三个对照均已核对。A1 的 HYP 漏报 185、误报 38，调整门槛后分别为 113、141。
