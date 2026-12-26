# ECG Insight Web

Day01–Day03 B：模拟界面、真实记录读取与本地 CNN 推理。

## 运行

在仓库根目录准备 Python 3.12 环境和 `data/` 下的真实 PTB-XL 文件（真实数据不提交）：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/data.txt -r requirements/evaluation.txt
```

Day03 起本地服务启动时会导入模型推理模块（默认浏览模式也会），需要本机可用的 CPU 版 PyTorch；本轮没有修改仓库依赖清单，本地验证使用 `.venv` 内已有的 PyTorch。模型权重、配置和标准化文件不提交仓库。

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

- `npm run dev` 只启动 Vite 前端，不提供 `/api`；需要看真实模式时用 `app.py`。
- `npm test` 用 Node 24 内置测试运行器执行 `tests/waveform.test.ts` 与 `tests/evaluation.test.ts`，没有新增测试框架依赖。
- `npm ci`、`npm test`、`npm run build` 均使用现有锁文件和依赖。

## 运行模式与固定目录

| 启动方式 | 页面记录 | 模型目录 | 说明 |
| --- | --- | --- | --- |
| 不传 `--model-run` | 训练记录 `[1, 2]` | 不启用 | 保留 Day02 的默认浏览入口 |
| `--model-run smoke` | 验证记录 `[8, 10]` | `artifacts/day02/cnn/smoke.pt` | 页面显示“试跑模型 · 仅验证流程” |
| `--model-run full` | 验证记录 `[8, 10]` | `artifacts/cnn/best.pt` | 页面显示“完整模型 · CNN” |

- 推理模式下编号锁定为 fold 9 中按数值 `ecg_id` 升序的前两条有效记录，接口和页面都不接受客户端指定其他编号。
- 服务只从启动时选定的固定目录读取 `config.json`、`normalization.json` 和权重文件；不接收客户端提供的权重路径。
- 推理服务运行时不读取 `val.csv`；`val.csv` 只供 A 的离线核对使用。
- 数据缺失、模型文件缺失、配置/标签/导联顺序不符或权重不可用时，接口返回失败状态，页面显示原因和重试，不生成或伪造分数，也不自动回退到模拟数据。
- 切到模拟演示后，真实推理结果组件会卸载；再切回真实模式不会残留旧预测。

## 数据来源与切换

- 顶部数据来源位置是紧凑的 `真实记录 / 模拟演示` 切换，**默认真实记录**。
- 真实浏览模式的记录由 `app.py` 从两张 CSV 计算，不硬编码；推理模式改用上述验证编号。
- 模拟演示只有用户主动切换后才进入，保留原四题、两页、门槛、STTC 漏报/误报/F1 汇总及对比交互；切回真实模式时不会残留模拟分数。
- “实验结果”页签在真实模式下禁用，并保留“未接入”提示和原因说明；真实模式只显示固定门槛 `0.50`，整组结果与可调门槛待接入。

## 本地 API

- `GET /api/samples` → 浏览模式 `{ "source": "ptbxl", "ids": [1, 2] }`；推理模式 `{ "source": "ptbxl", "ids": [8, 10] }`
- `GET /api/samples/{id}` → `{ "source": "ptbxl", "ecg_id": 8, "fs": 100, "unit": "mV", "leads": [...], "signal": [...], "labels": [...], "y": [...] }`
  - `signal` 为 12 行 × 1000 个有限数，原始 mV 数组。
  - `labels` 固定五类 `NORM, MI, STTC, CD, HYP`；`y` 为对应五位 0/1 真值。
  - 不返回患者号、原始诊断文本或预测分数。
- `GET /api/model` →
  - 浏览模式：`{ "mode": "browse", "model": "cnn", "run": null, "available": false }`
  - 推理模式：`{ "mode": "inference", "model": "cnn", "run": "smoke" | "full", "available": true | false }`
  - `available` 只有在配置、标准化、导联/标签顺序和权重全部通过严格加载后才为 `true`。
- `POST /api/predict`，请求体只能是 JSON `{ "ecg_id": 8 }`：
  - 成功：`{ "ecg_id": 8, "model_id": "cnn", "run": "smoke", "labels": [...], "p": [五位原值分数], "thresholds": [0.5, 0.5, 0.5, 0.5, 0.5] }`
  - 不返回 `y`、患者信息、权重路径或客户端可改的门槛。
  - 非法 JSON/额外字段/非整数编号返回 400；编号不在当前列表返回 404；未启用模型、模型不可用或真实样本不可用返回 503；其他内部错误返回 500。
  - 错误响应只含简短 `error`，不包含本机路径。
- 选择规则复用 `src/data.py` 的读表、数据库校验、SCP 标签映射和 `load_sample`；`src/inference.py` 负责严格加载模型、只标准化一次、CPU 推理并校验输入/输出。

## 真实记录与推理显示

- 左侧保留深色波形区、12 导联、2/4/10 秒窗口和拖动；主图、10 秒概览、缩略图都读取接口返回的同一组 mV 数组。
- 主图、概览和缩略图使用整条记录的同一个显示缩放（按记录最大绝对值计算），不使用训练集标准化，也不调用合成波形函数。
- 右侧保留记录选择、`数据集标注` 和真实推理面板；推理模式还显示 `模型预测`、固定门槛、五行分数条与判定。
- 真实推理使用完整 12 导联与 10 秒波形；只切换导联或时间窗不会改变同一记录的分数，页面有明确说明。
- 首次点击“开始分析”前不显示预测分数、判定或模型预测标签；加载中禁用按钮并清空旧结果。
- 换记录、切回浏览器来源或重新分析时，通过请求序号和 `AbortController` 清理旧请求；旧响应晚到不会覆盖新记录。
- 分数条使用固定 `0.50` 标记，判定用原始 `p` 与真值计算：命中、误报、漏报、正确排除；`0.4999` 与 `0.50` 这类两位小数相同的边界会自动增加显示精度，但判定仍用原值。
- 缺权重、标签错序、配置错误或真实样本缺失时显示原因和重试，不生成虚假分数。
- 模拟模式继续使用确定性合成波形，保留“合成示意”、教学演示提示和原两页交互。分数显示在两位小数相同的边界上自动增加精度，但判定始终使用原值；样本解释、逐条表格和分数轴使用同一格式。

## 已核验

- `python -m pytest tests -q -rs`：216 项通过，0 失败，0 跳过；其中 `tests/test_inference.py` 36 项，`tests/test_app.py` 42 项。
- `npm ci`：通过；`npm test`：16 项通过，0 失败，0 跳过；`npm run build`：通过。
- 真实浏览器（Edge 无头，1366×768 / 390×844）：
  - 默认浏览模式保留训练记录 `[1, 2]`、波形、数据集标注和模拟两页切换；`/api/model` 为 browse。
  - 用仓库外临时夹具模型（非 A 的权重）验证真实验证记录 `8, 10`：`真实 → 分析 → 切换记录 → 再分析 → 模拟演示 → 实验结果 → 返回真实`，页面分数与接口 `predict` 一致；只切导联、拖动时间窗后分数保持不变；模拟返回后旧预测已清空。
  - 延迟夹具验证：加载中显示“正在分析…”，切换记录后旧预测不出现，重新分析时先清空旧结果。
  - 缺权重和标签错序的临时副本：`/api/model` 为不可用，`/api/predict` 返回 503，页面显示“模型不可用”和重试，波形仍可浏览。
  - 实际启动命令 `smoke`、`full` 均能启动并锁定验证编号 `[8, 10]`；由于 A 的权重包尚未到位，当前 `/api/model` 的 `available` 为 `false`，`/api/predict` 返回 503。
- 截图、浏览器报告和夹具证据保存在仓库外的 `deliverables/day03-b/`，不进入 Git。

## 待验

- A 的实际 `smoke` 权重包与 `val.csv`（8 行）到位后，再运行 `--model-run smoke`：用当前页面对比 A 的 `val.csv` 中编号 8、10 的十个原始分数，最大绝对差应不超过 `1e-5`，固定 `0.50` 判定应一致，并确认页面显示真实试跑分数。
- A 的实际 `full` 权重包到位后，运行 `--model-run full` 并重复上述核对；正式权重未到位前，真实模型结果标识为待验。
- 当前浏览器主流程用的是仓库外合成夹具，不能替代 A 的真实权重验收。
