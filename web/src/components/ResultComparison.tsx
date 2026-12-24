import { STTC_LABEL_INDEX } from '../data'
import {
  aggregateLabel,
  compareThresholdModes,
  describeFalsePositiveChange,
  describeMissedChange,
} from '../lib/evaluation'
import type { DemoRecord } from '../types'
import { ScoreAxis } from './ScoreAxis'

interface ResultComparisonProps {
  records: DemoRecord[]
  fixedThresholds: number[]
  exampleThresholds: number[]
}

export function ResultComparison({
  records,
  fixedThresholds,
  exampleThresholds,
}: ResultComparisonProps) {
  const fixed = aggregateLabel(records, STTC_LABEL_INDEX, fixedThresholds)
  const example = aggregateLabel(records, STTC_LABEL_INDEX, exampleThresholds)
  const effect = compareThresholdModes(fixed, example)
  const fixedThreshold = fixedThresholds[STTC_LABEL_INDEX].toFixed(2)
  const exampleThreshold = exampleThresholds[STTC_LABEL_INDEX].toFixed(2)
  const sameThreshold =
    Math.abs(fixedThresholds[STTC_LABEL_INDEX] - exampleThresholds[STTC_LABEL_INDEX]) <
    0.000001
  const missedTone =
    effect.missedDelta < 0 ? 'lime' : effect.missedDelta > 0 ? 'coral' : 'neutral'
  const falsePositiveTone =
    effect.falsePositiveDelta < 0
      ? 'lime'
      : effect.falsePositiveDelta > 0
        ? 'coral'
        : 'neutral'
  const summaryCells = [
    '判断规则',
    '漏报',
    '误报',
    'F1',
    `固定 ${fixedThreshold}`,
    fixed.fn,
    fixed.fp,
    fixed.f1.toFixed(3),
    `示例 ${exampleThreshold}`,
    example.fn,
    example.fp,
    example.f1.toFixed(3),
  ]

  return (
    <section className="hero">
      <div>
        <p className="tiny">
          <i className="indicator" />
          {sameThreshold
            ? `判断门槛均为 ${fixedThreshold}`
            : `判断门槛　${fixedThreshold}　→　${exampleThreshold}`}
        </p>
        <h2>
          {effect.hasChange ? (
            <>
              <span className={missedTone}>
                {describeMissedChange(effect.missedDelta)}
              </span>
              ，
              <span className={falsePositiveTone}>
                {describeFalsePositiveChange(effect.falsePositiveDelta)}
              </span>
            </>
          ) : (
            <span className="neutral">判断无变化</span>
          )}
        </h2>
        <div className="summary">
          {summaryCells.map((cell, index) => (
            <span key={index}>{cell}</span>
          ))}
        </div>
      </div>
      <div className="flow">
        <ScoreAxis
          records={records}
          labelIndex={STTC_LABEL_INDEX}
          fixedThresholds={fixedThresholds}
          exampleThresholds={exampleThresholds}
        />
      </div>
    </section>
  )
}
