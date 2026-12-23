# ECG Insight Web

Day01 B 第一轮：按第二版交互参考实现“样本分析”和“实验结果”两页桌面布局，仅使用 `demo.json` 的模拟数据。

## 运行

在 `web/` 目录执行：

```powershell
npm install
npm run build
npm run dev
```

`npm run dev` 默认打开 `http://localhost:5173` 供本地查看；`npm run build` 会把构建产物写入 `web/dist/`（不提交）。

## 当前范围

- 顶部两个页签可以在“样本分析”和“实验结果”之间切换。
- 第一轮其余控件（样本、导联、观察窗、门槛、逐条回看）保持禁用，等待视觉审阅通过后的第二轮。
- 波形由 `src/lib/ecg.ts` 的本地确定性函数生成，判定与 F1 由 `src/lib/evaluation.ts` 从 `src/fixtures/demo.json` 计算。
- 页面与演示数据均在模拟模式下展示；正式接入前不连接后端。
