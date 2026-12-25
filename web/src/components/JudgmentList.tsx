import { LABEL_DESCRIPTIONS } from '../data'
import { getJudgmentChange, getVerdict, isImprovement } from '../lib/evaluation'
import { formatScore } from '../lib/format'
import type { DemoRecord, ThresholdMode } from '../types'
import { Icon } from './Icon'

interface JudgmentListProps {
  record: DemoRecord
  records: DemoRecord[]
  recordIndex: number
  labels: string[]
  fixedThresholds: number[]
  exampleThresholds: number[]
  thresholdMode: ThresholdMode
  onThresholdModeChange: (mode: ThresholdMode) => void
  onRecordChange: (index: number) => void
  onCompareAll: () => void
}

export function JudgmentList({
  record,
  records,
  recordIndex,
  labels,
  fixedThresholds,
  exampleThresholds,
  thresholdMode,
  onThresholdModeChange,
  onRecordChange,
  onCompareAll,
}: JudgmentListProps) {
  const thresholds = thresholdMode === 'example' ? exampleThresholds : fixedThresholds
  const otherThresholds = thresholdMode === 'example' ? fixedThresholds : exampleThresholds
  const sttcVerdict = getVerdict(record, 2, thresholds)
  const otherSttcVerdict = getVerdict(record, 2, otherThresholds)
  const sttcNote =
    sttcVerdict === otherSttcVerdict
      ? `两种规则均为${sttcVerdict}`
      : thresholdMode === 'example'
        ? `从${otherSttcVerdict}变为${sttcVerdict}`
        : `按统一门槛判为${sttcVerdict}`
  const missingVerdict = sttcVerdict === '误报' || sttcVerdict === '漏报'
  const selectedLabels = labels.filter(
    (_, index) => record.p[index] >= thresholds[index],
  )
  const referenceLabels = labels.filter((_, index) => record.y[index] === 1)
  const threshold = thresholds[2]
  const recordNumber = String(recordIndex + 1).padStart(2, '0')
  const recordCountText = String(records.length).padStart(2, '0')

  return (
    <aside>
      <div className="row between">
        <div>
          <div className="eyebrow">
            样本　/　{recordNumber} OF {recordCountText}
          </div>
          <div className="picker">
            <select
              aria-label="选择模拟样本"
              value={recordIndex}
              onChange={(event) => onRecordChange(Number(event.target.value))}
            >
              {records.map((sample, index) => (
                <option key={sample.ecg_id} value={index}>
                  {sample.ecg_id}
                </option>
              ))}
            </select>
            <Icon name="down" />
          </div>
        </div>
        <div className="row">
          <button
            className="round"
            type="button"
            aria-label="上一条"
            onClick={() => onRecordChange((recordIndex - 1 + records.length) % records.length)}
          >
            <Icon name="left" />
          </button>
          <button
            className="round"
            type="button"
            aria-label="下一条"
            onClick={() => onRecordChange((recordIndex + 1) % records.length)}
          >
            <Icon name="right" />
          </button>
        </div>
      </div>

      <div className="row answers">
        参考答案
        {referenceLabels.map((label) => (
          <b key={label}>{label}</b>
        ))}
      </div>

      <div className="rule row between">
        <strong>判断门槛</strong>
        <div className="seg">
          <button
            type="button"
            aria-pressed={thresholdMode === 'fixed'}
            onClick={() => onThresholdModeChange('fixed')}
          >
            统一 {fixedThresholds[0].toFixed(2)}
          </button>
          <button
            type="button"
            aria-pressed={thresholdMode === 'example'}
            onClick={() => onThresholdModeChange('example')}
          >
            分类别示例
          </button>
        </div>
      </div>

      <div className="scorelist">
        <div className="score head">
          <span>标签</span>
          <span>分数与门槛</span>
          <span />
          <span>判定</span>
        </div>
        {labels.map((label, index) => {
          const verdict = getVerdict(record, index, thresholds)
          const change = getJudgmentChange(
            record,
            index,
            fixedThresholds,
            exampleThresholds,
          )
          const tone =
            verdict === '漏报' || verdict === '误报'
              ? 'wrong'
              : isImprovement(change)
                ? 'changed'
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
                title={`门槛 ${thresholds[index].toFixed(2)}`}
              >
                <i style={{ width: `${record.p[index] * 100}%` }} />
                <em style={{ left: `${thresholds[index] * 100}%` }} />
              </div>
              <div className="num">
                {formatScore(record.p[index], [thresholds[index]])}
              </div>
              <div className="tag">{verdict}</div>
            </div>
          )
        })}
      </div>

      <div
        className={`note ${missingVerdict ? 'warn' : ''}`}
        aria-live="polite"
      >
        <span className="circle">
          <Icon name={missingVerdict ? 'alert' : 'check'} />
        </span>
        <div>
          <strong>STTC {sttcNote}</strong>
          <p>
            分数 {formatScore(record.p[2], [threshold])}{' '}
            {record.p[2] >= threshold ? '达到' : '低于'}当前门槛{' '}
            {threshold.toFixed(2)}。
            {selectedLabels.length > 0
              ? `已勾选 ${selectedLabels.join('、')}`
              : '未勾选任何标签'}
            。
          </p>
        </div>
      </div>

      <button
        className="black action"
        type="button"
        onClick={onCompareAll}
      >
        对比全部样本
        <Icon name="arrow" />
      </button>
    </aside>
  )
}
