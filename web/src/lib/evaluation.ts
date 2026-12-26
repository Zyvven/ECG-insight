import type { DemoRecord } from '../types'

export type Verdict = '命中' | '误报' | '漏报' | '正确排除'
export type JudgmentChange = '—' | '纠正漏报' | '新增误报' | '新增漏报' | '纠正误报'

export function getBinaryVerdict(
  truth: number,
  score: number,
  threshold: number,
): Verdict {
  const detected = score >= threshold
  if (detected) {
    return truth === 1 ? '命中' : '误报'
  }
  return truth === 1 ? '漏报' : '正确排除'
}

export function getVerdict(
  record: DemoRecord,
  labelIndex: number,
  thresholds: number[],
): Verdict {
  return getBinaryVerdict(
    record.y[labelIndex],
    record.p[labelIndex],
    thresholds[labelIndex],
  )
}

export function getJudgmentChange(
  record: DemoRecord,
  labelIndex: number,
  beforeThresholds: number[],
  afterThresholds: number[],
): JudgmentChange {
  const before = getVerdict(record, labelIndex, beforeThresholds)
  const after = getVerdict(record, labelIndex, afterThresholds)
  if (before === after) return '—'
  if (before === '漏报' && after === '命中') return '纠正漏报'
  if (before === '正确排除' && after === '误报') return '新增误报'
  if (before === '命中' && after === '漏报') return '新增漏报'
  if (before === '误报' && after === '正确排除') return '纠正误报'
  return '—'
}

export function isImprovement(change: JudgmentChange): boolean {
  return change === '纠正漏报' || change === '纠正误报'
}

export function isRegression(change: JudgmentChange): boolean {
  return change === '新增漏报' || change === '新增误报'
}

export interface DetectionTotals {
  tp: number
  fp: number
  tn: number
  fn: number
  f1: number
}

export function aggregateLabel(
  records: DemoRecord[],
  labelIndex: number,
  thresholds: number[],
): DetectionTotals {
  let tp = 0
  let fp = 0
  let tn = 0
  let fn = 0

  for (const record of records) {
    const verdict = getVerdict(record, labelIndex, thresholds)
    if (verdict === '命中') tp += 1
    else if (verdict === '误报') fp += 1
    else if (verdict === '漏报') fn += 1
    else tn += 1
  }

  const denominator = 2 * tp + fn + fp
  return {
    tp,
    fp,
    tn,
    fn,
    f1: denominator === 0 ? 0 : (2 * tp) / denominator,
  }
}

export interface ThresholdEffect {
  missedDelta: number
  falsePositiveDelta: number
  hasChange: boolean
}

export function compareThresholdModes(
  fixed: DetectionTotals,
  example: DetectionTotals,
): ThresholdEffect {
  const missedDelta = example.fn - fixed.fn
  const falsePositiveDelta = example.fp - fixed.fp
  return {
    missedDelta,
    falsePositiveDelta,
    hasChange: missedDelta !== 0 || falsePositiveDelta !== 0,
  }
}

export function describeMissedChange(delta: number): string {
  if (delta === 0) return '漏报无变化'
  return `${delta > 0 ? '多漏' : '少漏'} ${Math.abs(delta)} 条`
}

export function describeFalsePositiveChange(delta: number): string {
  if (delta === 0) return '误报无变化'
  return `${delta > 0 ? '多报' : '少报'} ${Math.abs(delta)} 条`
}
