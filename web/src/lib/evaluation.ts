import type { DemoRecord } from '../types'

export type Verdict = '命中' | '误报' | '漏报' | '正确排除'
export type JudgmentChange = '—' | '纠正漏报' | '新增误报'

export function getVerdict(
  record: DemoRecord,
  labelIndex: number,
  thresholds: number[],
): Verdict {
  const detected = record.p[labelIndex] >= thresholds[labelIndex]
  if (detected) {
    return record.y[labelIndex] === 1 ? '命中' : '误报'
  }
  return record.y[labelIndex] === 1 ? '漏报' : '正确排除'
}

export function getJudgmentChange(
  record: DemoRecord,
  labelIndex: number,
  fixedThresholds: number[],
  exampleThresholds: number[],
): JudgmentChange {
  const before = getVerdict(record, labelIndex, fixedThresholds)
  const after = getVerdict(record, labelIndex, exampleThresholds)
  if (before === after) return '—'
  return after === '命中' ? '纠正漏报' : '新增误报'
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
