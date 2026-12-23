import { LABEL_DESCRIPTIONS } from '../data'
import { getJudgmentChange, getVerdict } from '../lib/evaluation'
import type { DemoRecord } from '../types'
import { Icon } from './Icon'

interface JudgmentListProps {
  record: DemoRecord
  records: DemoRecord[]
  recordIndex: number
  recordCount: number
  labels: string[]
  fixedThresholds: number[]
  exampleThresholds: number[]
}

export function JudgmentList({
  record,
  records,
  recordIndex,
  recordCount,
  labels,
  fixedThresholds,
  exampleThresholds,
}: JudgmentListProps) {
  const thresholds = exampleThresholds
  const sttcVerdict = getVerdict(record, 2, thresholds)
  const fixedSttcVerdict = getVerdict(record, 2, fixedThresholds)
  const sttcNote = sttcVerdict === fixedSttcVerdict
    ? `两种规则均为${sttcVerdict}`
    : `从${fixedSttcVerdict}变为${sttcVerdict}`
  const missingVerdict = sttcVerdict === '误报' || sttcVerdict === '漏报'
  const selectedLabels = labels.filter(
    (_, index) => record.p[index] >= thresholds[index],
  )
  const referenceLabels = labels.filter((_, index) => record.y[index] === 1)
  const threshold = thresholds[2]
  const recordNumber = String(recordIndex + 1).padStart(2, '0')
  const recordCountText = String(recordCount).padStart(2, '0')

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
              defaultValue={recordIndex}
              disabled
              title="第二轮开放：选择模拟样本"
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
            disabled
            title="第二轮开放：切换样本"
          >
            <Icon name="left" />
          </button>
          <button
            className="round"
            type="button"
            aria-label="下一条"
            disabled
            title="第二轮开放：切换样本"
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
            aria-pressed={false}
            disabled
            title="第二轮开放：切换门槛"
          >
            统一 {fixedThresholds[0].toFixed(2)}
          </button>
          <button
            type="button"
            aria-pressed
            disabled
            title="第二轮开放：切换门槛"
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
              : verdict === '命中'
                ? change === '—'
                  ? 'hit'
                  : 'changed'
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
              <div className="num">{record.p[index].toFixed(2)}</div>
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
            分数 {record.p[2].toFixed(2)}{' '}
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
        disabled
        title="第二轮开放：进入实验结果页"
      >
        对比全部样本
        <Icon name="arrow" />
      </button>
    </aside>
  )
}
