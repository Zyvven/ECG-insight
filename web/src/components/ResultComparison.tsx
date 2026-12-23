import { STTC_LABEL_INDEX } from '../data'
import { aggregateLabel } from '../lib/evaluation'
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
  const fewerMissed = fixed.fn - example.fn
  const moreFalsePositives = example.fp - fixed.fp
  const fixedThreshold = fixedThresholds[STTC_LABEL_INDEX].toFixed(2)
  const exampleThreshold = exampleThresholds[STTC_LABEL_INDEX].toFixed(2)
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
          判断门槛　{fixedThreshold}　→　{exampleThreshold}
        </p>
        <h2>
          <span className="lime">少漏 {fewerMissed} 条</span>，
          <span className="coral">多报 {moreFalsePositives} 条</span>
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
