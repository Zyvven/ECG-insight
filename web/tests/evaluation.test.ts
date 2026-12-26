import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import {
  aggregateLabel,
  compareThresholdModes,
  describeFalsePositiveChange,
  describeMissedChange,
  getJudgmentChange,
  getVerdict,
  getBinaryVerdict,
} from '../src/lib/evaluation.ts'
import { validateModelInfo, validatePrediction } from '../src/lib/api.ts'
import { formatScore } from '../src/lib/format.ts'
import type { DemoData, DemoRecord } from '../src/types.ts'

const STTC = 2
const FIXED = [0.5, 0.5, 0.5, 0.5, 0.5]
const EXAMPLE = [0.5, 0.5, 0.35, 0.5, 0.5]
const RAISED = [0.5, 0.5, 0.7, 0.5, 0.5]
const fixture = JSON.parse(
  readFileSync(new URL('../src/fixtures/demo.json', import.meta.url), 'utf8'),
) as DemoData

function syntheticRecord(score: number, positive: number): DemoRecord {
  return {
    ecg_id: 'synthetic',
    y: [0, 0, positive, 0, 0],
    p: [0, 0, score, 0, 0],
  }
}

test('四种判断改变按前后判定和标注区分', () => {
  assert.equal(
    getJudgmentChange(syntheticRecord(0.42, 1), STTC, FIXED, EXAMPLE),
    '纠正漏报',
  )
  assert.equal(
    getJudgmentChange(syntheticRecord(0.42, 0), STTC, FIXED, EXAMPLE),
    '新增误报',
  )
  assert.equal(
    getJudgmentChange(syntheticRecord(0.6, 1), STTC, FIXED, RAISED),
    '新增漏报',
  )
  assert.equal(
    getJudgmentChange(syntheticRecord(0.6, 0), STTC, FIXED, RAISED),
    '纠正误报',
  )
  assert.equal(
    getJudgmentChange(syntheticRecord(0.42, 1), STTC, FIXED, FIXED),
    '—',
  )
})

test('四条模拟题的 STTC 汇总和 F1 与验收表一致', () => {
  const fixed = aggregateLabel(fixture.records, STTC, FIXED)
  const example = aggregateLabel(fixture.records, STTC, EXAMPLE)

  assert.deepEqual(
    { tp: fixed.tp, fp: fixed.fp, tn: fixed.tn, fn: fixed.fn },
    { tp: 1, fp: 0, tn: 2, fn: 1 },
  )
  assert.ok(Math.abs(fixed.f1 - 2 / 3) < 1e-12)
  assert.deepEqual(
    { tp: example.tp, fp: example.fp, tn: example.tn, fn: example.fn },
    { tp: 2, fp: 1, tn: 1, fn: 0 },
  )
  assert.ok(Math.abs(example.f1 - 4 / 5) < 1e-12)
  assert.equal(
    getJudgmentChange(fixture.records[0], STTC, FIXED, EXAMPLE),
    '纠正漏报',
  )
  assert.equal(
    getJudgmentChange(fixture.records[1], STTC, FIXED, EXAMPLE),
    '新增误报',
  )
  assert.equal(getVerdict(fixture.records[2], STTC, FIXED), '命中')
})

test('临时副本把 demo-01 的 STTC 改为 0.34 后，示例 F1 为 0.500', () => {
  const modified = JSON.parse(JSON.stringify(fixture)) as DemoData
  modified.records[0].p[STTC] = 0.34

  assert.equal(getVerdict(modified.records[0], STTC, FIXED), '漏报')
  assert.equal(getVerdict(modified.records[0], STTC, EXAMPLE), '漏报')
  const modifiedExample = aggregateLabel(modified.records, STTC, EXAMPLE)
  assert.deepEqual(
    {
      tp: modifiedExample.tp,
      fp: modifiedExample.fp,
      tn: modifiedExample.tn,
      fn: modifiedExample.fn,
    },
    { tp: 1, fp: 1, tn: 1, fn: 1 },
  )
  assert.ok(Math.abs(modifiedExample.f1 - 0.5) < 1e-12)
  assert.equal(fixture.records[0].p[STTC], 0.42)
})

test('门槛降低与提高时，得失文案方向正确且不出现负数', () => {
  const fixed = aggregateLabel(fixture.records, STTC, FIXED)
  const example = aggregateLabel(fixture.records, STTC, EXAMPLE)
  const lowered = compareThresholdModes(fixed, example)
  assert.deepEqual(lowered, {
    missedDelta: -1,
    falsePositiveDelta: 1,
    hasChange: true,
  })
  assert.equal(describeMissedChange(lowered.missedDelta), '少漏 1 条')
  assert.equal(describeFalsePositiveChange(lowered.falsePositiveDelta), '多报 1 条')

  const raised = aggregateLabel(fixture.records, STTC, RAISED)
  const raisedEffect = compareThresholdModes(fixed, raised)
  assert.deepEqual(raisedEffect, {
    missedDelta: 1,
    falsePositiveDelta: 0,
    hasChange: true,
  })
  assert.equal(describeMissedChange(raisedEffect.missedDelta), '多漏 1 条')
  assert.equal(
    describeFalsePositiveChange(raisedEffect.falsePositiveDelta),
    '误报无变化',
  )
  assert.equal(describeFalsePositiveChange(-1), '少报 1 条')
  assert.ok(!describeMissedChange(-1).includes('-'))

  const same = compareThresholdModes(fixed, aggregateLabel(fixture.records, STTC, FIXED))
  assert.deepEqual(same, {
    missedDelta: 0,
    falsePositiveDelta: 0,
    hasChange: false,
  })
  assert.equal(describeMissedChange(0), '漏报无变化')
  assert.equal(describeFalsePositiveChange(0), '误报无变化')
})

test('分数与门槛两位相同时自动增加显示精度，原始相等不增加', () => {
  assert.equal(formatScore(0.4999, [0.5]), '0.4999')
  assert.equal(formatScore(0.5, [0.5]), '0.50')
  assert.equal(formatScore(0.42, [0.5, 0.35]), '0.42')
  assert.equal(formatScore(0.500001, [0.5]), '0.500001')
  assert.equal(formatScore(0.49999, 0.5), '0.49999')
  assert.equal(formatScore(0.35, [0.35]), '0.35')
})

test('临时副本 0.4999 低于 0.50，0.50 等于 0.50：判断仍用原值', () => {
  const modified = JSON.parse(JSON.stringify(fixture)) as DemoData
  modified.records[0].p[STTC] = 0.4999
  const below = modified.records[0]
  const selectedAtFixed = below.p
    .map((score, index) => (score >= FIXED[index] ? index : -1))
    .filter((index) => index >= 0)

  assert.equal(getVerdict(below, STTC, FIXED), '漏报')
  assert.deepEqual(selectedAtFixed, [1])
  assert.equal(formatScore(below.p[STTC], FIXED[STTC]), '0.4999')

  const atBoundary: DemoRecord = { ...below, p: [...below.p] }
  atBoundary.p[STTC] = 0.5
  const selectedAtBoundary = atBoundary.p
    .map((score, index) => (score >= FIXED[index] ? index : -1))
    .filter((index) => index >= 0)

  assert.equal(getVerdict(atBoundary, STTC, FIXED), '命中')
  assert.deepEqual(selectedAtBoundary, [1, STTC])
  assert.equal(formatScore(atBoundary.p[STTC], FIXED[STTC]), '0.50')
  assert.equal(fixture.records[0].p[STTC], 0.42)
})

test('真实推理按固定门槛 0.50 的原始值区分四种判定', () => {
  assert.equal(getBinaryVerdict(1, 0.4999, 0.5), '漏报')
  assert.equal(getBinaryVerdict(0, 0.4999, 0.5), '正确排除')
  assert.equal(getBinaryVerdict(1, 0.5, 0.5), '命中')
  assert.equal(getBinaryVerdict(0, 0.5, 0.5), '误报')
  assert.equal(formatScore(0.4999, [0.5]), '0.4999')
  assert.equal(formatScore(0.5, [0.5]), '0.50')
})

test('真实模型状态与预测响应必须匹配约定字段', () => {
  assert.deepEqual(
    validateModelInfo({
      mode: 'browse',
      model: 'cnn',
      run: null,
      available: false,
    }),
    { mode: 'browse', model: 'cnn', run: null, available: false },
  )
  assert.deepEqual(
    validateModelInfo({
      mode: 'inference',
      model: 'cnn',
      run: 'full',
      available: false,
    }),
    { mode: 'inference', model: 'cnn', run: 'full', available: false },
  )
  assert.throws(() =>
    validateModelInfo({
      mode: 'inference',
      model: 'cnn',
      run: null,
      available: true,
    }),
  )
  assert.throws(() =>
    validateModelInfo({
      mode: 'browse',
      model: 'cnn',
      run: 'smoke',
      available: false,
    }),
  )

  const labels = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
  const payload = {
    ecg_id: 8,
    model_id: 'cnn',
    run: 'smoke',
    labels,
    p: [0.08, 0.91, 0.4999, 0.16, 0.07],
    thresholds: [0.5, 0.5, 0.5, 0.5, 0.5],
  }
  assert.deepEqual(validatePrediction(payload, 8), payload)
  assert.throws(() =>
    validatePrediction(
      { ...payload, thresholds: [0.35, 0.5, 0.5, 0.5, 0.5] },
      8,
    ),
  )
  assert.throws(() =>
    validatePrediction({ ...payload, labels: [...labels].reverse() }, 8),
  )
  assert.throws(() =>
    validatePrediction({ ...payload, p: [0.1, 0.2, Number.NaN, 0.4, 0.5] }, 8),
  )
  assert.throws(() => validatePrediction({ ...payload, ecg_id: 10 }, 8))
  assert.throws(() => validatePrediction({ ...payload, run: 'other' }, 8))
})
