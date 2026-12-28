import { LABEL_DESCRIPTIONS } from '../data'
import {
  VALIDATION_COMPARISONS,
  VALIDATION_LABELS,
  barPercent,
  buildValidationComparison,
  describeCountChange,
  formatCount,
  formatDeltaValue,
  formatThreshold,
  validationLabelIndex,
  type ValidationComparisonId,
} from '../lib/validationMetrics'
import type {
  MetricsSplit,
  ResultsMetricsFile,
  ValidationLabel,
  ValidationThresholdsFile,
} from '../types'
import { Icon } from './Icon'

interface ValidationComparisonProps {
  metrics: ResultsMetricsFile
  thresholds: ValidationThresholdsFile
  label: ValidationLabel
  onLabelChange: (label: ValidationLabel) => void
  comparisonId: ValidationComparisonId
  onComparisonChange: (id: ValidationComparisonId) => void
  split: MetricsSplit
}

function toneFor(delta: number): string {
  if (delta < 0) return 'lime'
  if (delta > 0) return 'coral'
  return 'neutral'
}

export function ValidationComparison({
  metrics,
  thresholds,
  label,
  onLabelChange,
  comparisonId,
  onComparisonChange,
  split,
}: ValidationComparisonProps) {
  const result = buildValidationComparison(
    metrics,
    thresholds,
    comparisonId,
    label,
    split,
  )
  const labelDescription = LABEL_DESCRIPTIONS[validationLabelIndex(label)]
  const [fnChange, fpChange] = result.changes
  const scaleMax = result.maxCount

  return (
    <section
      className="validationExplorer"
      aria-label={`${split === 'test' ? '正式测试集' : '验证集'}四组对照`}
    >
      <div className="validationControls">
        <div className="validationControlGroup">
          <span
            className="validationControlLabel"
            id="validation-category-label"
          >
            类别　<b>当前 {label} · {labelDescription}</b>
          </span>
          <div
            className="validationChoiceGroup"
            role="group"
            aria-labelledby="validation-category-label"
          >
            {VALIDATION_LABELS.map((item, index) => {
              const selected = item === label
              return (
                <button
                  key={item}
                  type="button"
                  className="validationChoice"
                  aria-pressed={selected}
                  aria-label={`${item} ${LABEL_DESCRIPTIONS[index]}`}
                  title={`查看 ${item}（${LABEL_DESCRIPTIONS[index]}）`}
                  onClick={() => onLabelChange(item)}
                >
                  {item}
                  {selected ? <Icon name="check" /> : null}
                </button>
              )
            })}
          </div>
        </div>
        <div className="validationControlGroup">
          <span
            className="validationControlLabel"
            id="validation-comparison-label"
          >
            对照　<b>当前 {result.comparison.label}</b>
          </span>
          <div
            className="validationChoiceGroup"
            role="group"
            aria-labelledby="validation-comparison-label"
          >
            {VALIDATION_COMPARISONS.map((comparison) => {
              const selected = comparison.id === comparisonId
              return (
                <button
                  key={comparison.id}
                  type="button"
                  className="validationChoice"
                  aria-pressed={selected}
                  onClick={() => onComparisonChange(comparison.id)}
                >
                  {comparison.label}
                  {selected ? <Icon name="check" /> : null}
                </button>
              )
            })}
          </div>
        </div>
      </div>

      <div className="hero validationHero">
        <p className="tiny">
          <i className="indicator" />
          当前类别 {label} · {labelDescription}　/　当前对照{' '}
          {result.comparison.label}
        </p>
        <h2>
          <span className={toneFor(fnChange.delta)}>
            {describeCountChange('漏报', fnChange.delta)}
          </span>
          ，
          <span className={toneFor(fpChange.delta)}>
            {describeCountChange('误报', fpChange.delta)}
          </span>
        </h2>
        <p className="validationCompareLine">
          <span>
            <b>{result.before.id}</b> {result.before.trainingLabel} ·{' '}
            {result.before.ruleLabel}{' '}
            <strong>{formatThreshold(result.beforeThreshold)}</strong>
          </span>
          <span className="validationCompareArrow" aria-hidden="true">
            →
          </span>
          <span>
            <b>{result.after.id}</b> {result.after.trainingLabel} ·{' '}
            {result.after.ruleLabel}{' '}
            <strong>{formatThreshold(result.afterThreshold)}</strong>
          </span>
        </p>

        <div className="validationBars">
          {result.changes.map((change) => (
            <div className="validationDeltaRow" key={change.key}>
              <div className="validationDeltaLabel">
                <strong>{change.name}</strong>
                <small>
                  {change.key === 'fn' ? '应选未选' : '不应选却选了'}
                </small>
              </div>
              <div className="validationDeltaBars">
                {[
                  {
                    caption: `原数 · ${result.before.id}`,
                    value: change.before,
                  },
                  {
                    caption: `现数 · ${result.after.id}`,
                    value: change.after,
                  },
                ].map((bar) => (
                  <div className="validationBar" key={bar.caption}>
                    <div className="validationBarHead">
                      <span>{bar.caption}</span>
                      <b>{formatCount(bar.value)}</b>
                    </div>
                    <div
                      className="validationBarTrack"
                      role="img"
                      aria-label={`${bar.caption} ${change.name} ${bar.value} 条`}
                    >
                      <i
                        style={{
                          width: `${barPercent(bar.value, scaleMax)}%`,
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>
              <div className="validationDeltaNet">
                <span>净变化</span>
                <strong className={toneFor(change.delta)}>
                  {formatDeltaValue(change.delta)}
                </strong>
              </div>
            </div>
          ))}
        </div>
        <p className="validationScale">
          {scaleMax === 0
            ? '条形刻度：本对照的漏报和误报均为 0 条'
            : `条形共用刻度：0 – ${formatCount(scaleMax)} 条`}
        </p>
        <p className="validationNote">
          净变化是比较后减比较前的计数差，不代表逐条配对后纠正或新增的数量。
        </p>
      </div>
    </section>
  )
}
