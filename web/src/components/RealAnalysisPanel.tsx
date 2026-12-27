import { LABEL_DESCRIPTIONS } from '../data'
import type { ModelInfoController } from '../hooks/useModelInfo'
import type { RealPredictionController } from '../hooks/useRealPrediction'
import { getBinaryVerdict } from '../lib/evaluation'
import { formatScore } from '../lib/format'
import type { RealPrediction, RealSample } from '../types'
import { Icon } from './Icon'

const FIXED_THRESHOLD = 0.5

interface RealAnalysisPanelProps {
  model: ModelInfoController
  sample: RealSample | null
  sampleReady: boolean
  prediction: RealPredictionController
}

interface RealPredictionResultProps {
  sample: RealSample
  prediction: RealPrediction
}

function RealPredictionResult({
  sample,
  prediction,
}: RealPredictionResultProps) {
  const predictedLabels = sample.labels.filter(
    (_, index) => prediction.p[index] >= FIXED_THRESHOLD,
  )

  return (
    <div className="realPrediction" aria-live="polite">
      <div className="row answers modelPrediction">
        模型预测
        {predictedLabels.length > 0 ? (
          predictedLabels.map((label) => <b key={label}>{label}</b>)
        ) : (
          <span className="realMuted">未勾选</span>
        )}
      </div>
      <div className="rule row between">
        <strong>模型判定</strong>
        <span className="fixedThreshold">
          固定门槛 {FIXED_THRESHOLD.toFixed(2)}
        </span>
      </div>
      <div className="scorelist realScorelist">
        <div className="score head">
          <span>标签</span>
          <span>分数与门槛</span>
          <span />
          <span>判定</span>
        </div>
        {sample.labels.map((label, index) => {
          const verdict = getBinaryVerdict(
            sample.y[index],
            prediction.p[index],
            FIXED_THRESHOLD,
          )
          const tone =
            verdict === '漏报' || verdict === '误报'
              ? 'wrong'
              : verdict === '命中'
                ? 'hit'
                : ''
          return (
            <div className={`score ${tone}`} key={label}>
              <div>
                <b>{label}</b>
                <small>{LABEL_DESCRIPTIONS[index]}</small>
              </div>
              <div
                className="track"
                title={`门槛 ${FIXED_THRESHOLD.toFixed(2)}`}
              >
                <i style={{ width: `${prediction.p[index] * 100}%` }} />
                <em style={{ left: `${FIXED_THRESHOLD * 100}%` }} />
              </div>
              <div className="num">
                {formatScore(prediction.p[index], [FIXED_THRESHOLD])}
              </div>
              <div className="tag">{verdict}</div>
            </div>
          )
        })}
      </div>
    </div>
  )
}

function ScopeNote() {
  return (
    <p className="realScopeNote">
      样本页固定门槛 {FIXED_THRESHOLD.toFixed(2)}
      ；整组验证结果见“实验结果”页。
    </p>
  )
}

export function RealAnalysisPanel({
  model,
  sample,
  sampleReady,
  prediction,
}: RealAnalysisPanelProps) {
  if (model.status === 'loading') {
    return (
      <div className="realAnalysis">
        <div className="realNotice" role="status">
          <strong>正在检查模型状态…</strong>
          <p>确认当前选定的模型运行模式和可用性。</p>
        </div>
        <ScopeNote />
      </div>
    )
  }

  if (model.status === 'error') {
    return (
      <div className="realAnalysis">
        <div className="realNotice" role="alert">
          <strong>模型状态不可用</strong>
          <p>{model.error ?? '读取模型状态失败。'}</p>
          <button className="retryButton" type="button" onClick={model.retry}>
            重试
          </button>
        </div>
        <ScopeNote />
      </div>
    )
  }

  const info = model.info
  if (!info || info.mode === 'browse') {
    return (
      <div className="realAnalysis">
        <div className="realNotice">
          <strong>未启用推理</strong>
          <p>
            当前为浏览模式，只展示真实波形与数据集标注；使用 --model-run smoke
            或 full 启动后可分析。
          </p>
        </div>
        <ScopeNote />
      </div>
    )
  }

  const unavailable = !info.available
  const currentPrediction =
    prediction.prediction &&
    sample &&
    prediction.prediction.ecg_id === sample.ecg_id &&
    prediction.prediction.run === info.run
      ? prediction.prediction
      : null
  const canAnalyze = sampleReady && sample !== null && !unavailable
  const loading = prediction.status === 'loading'

  return (
    <div className="realAnalysis">
      {unavailable ? (
        <div className="realNotice" role="alert">
          <strong>模型不可用</strong>
          <p>模型配置、权重或标准化参数不完整，请检查模型包后重试。</p>
          <button className="retryButton" type="button" onClick={model.retry}>
            重试
          </button>
        </div>
      ) : (
        <>
          <button
            className="black action inferenceStart"
            type="button"
            disabled={!canAnalyze || loading}
            onClick={prediction.analyze}
          >
            {loading ? '正在分析…' : '开始分析'}
            {!loading ? <Icon name="arrow" /> : null}
          </button>
          <p className="inferenceHint">
            当前为验证集前两条记录；模型使用完整 12 导联和 10 秒波形，切换导联或时间窗不会改变分数。
          </p>
          {prediction.status === 'error' ? (
            <div className="realNotice inferenceError" role="alert">
              <strong>分析失败</strong>
              <p>{prediction.error ?? '模型分析失败。'}</p>
              <button
                className="retryButton"
                type="button"
                onClick={prediction.analyze}
              >
                重试
              </button>
            </div>
          ) : null}
          {currentPrediction && sample ? (
            <RealPredictionResult
              sample={sample}
              prediction={currentPrediction}
            />
          ) : null}
        </>
      )}
      <ScopeNote />
    </div>
  )
}
