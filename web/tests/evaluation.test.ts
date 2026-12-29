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
import {
  fetchResultsMetrics,
  validateTestMetricsPayload,
  validateMetricsPayload,
  validateModelInfo,
  validatePrediction,
} from '../src/lib/api.ts'
import { formatScore } from '../src/lib/format.ts'
import {
  FROZEN_DAY04_MANIFEST_SHA256,
  TEST_MICRO_COUNT,
  TEST_SAMPLE_COUNT,
  VALIDATION_LABELS,
  barPercent,
  buildValidationComparison,
  describeCountChange,
  formatCount,
  formatDeltaValue,
  formatMetric,
  formatThreshold,
  microCountForSplit,
  sampleCountForSplit,
} from '../src/lib/validationMetrics.ts'
import { sampleDatasetLabel } from '../src/lib/sampleDatasetLabel.ts'
import type {
  DemoData,
  DemoRecord,
  ValidationGroup,
  ValidationLabel,
  ValidationLabelMetric,
  ValidationMetricsBundle,
  TestMetricsBundle,
} from '../src/types.ts'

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

type CountTuple = [number, number, number, number]

const BASE_COUNTS: Record<ValidationLabel, CountTuple> = {
  NORM: [844, 215, 976, 111],
  MI: [317, 92, 1514, 223],
  STTC: [343, 114, 1504, 185],
  CD: [313, 57, 1594, 182],
  HYP: [83, 38, 1840, 185],
}

const TEST_BASE_COUNTS = Object.fromEntries(
  Object.entries(BASE_COUNTS).map(([label, counts]) => {
    const [tp, fp, tn, fn] = counts as CountTuple
    return [label, [tp, fp, tn + 12, fn]] as const
  }),
) as Record<ValidationLabel, CountTuple>

const MODEL_SHA_KEYS = ['cnn', 'cnn_weighted'].flatMap((model) =>
  [
    'best.pt',
    'config.json',
    'normalization.json',
    'history.csv',
    'val.csv',
  ].map((file) => `${model}/${file}`),
)

const VALIDATION_MANIFEST_SHA_KEYS = [
  'metrics.json',
  'thresholds.json',
  ...MODEL_SHA_KEYS,
]

function validationLeaf([tp, fp, tn, fn]: CountTuple): ValidationLabelMetric {
  const precision = tp + fp === 0 ? 0 : tp / (tp + fp)
  const recall = tp + fn === 0 ? 0 : tp / (tp + fn)
  const f1 = 2 * tp + fp + fn === 0 ? 0 : (2 * tp) / (2 * tp + fp + fn)
  return {
    tp,
    fp,
    tn,
    fn,
    precision,
    recall,
    f1,
    auroc: 0.93,
    auprc: 0.82,
  }
}

function makeGroup(
  hyp: CountTuple,
  baseCounts: Record<ValidationLabel, CountTuple>,
): ValidationGroup {
  const leaves = VALIDATION_LABELS.map(
    (label) =>
      [label, validationLeaf(label === 'HYP' ? hyp : baseCounts[label])] as const,
  )
  const byLabel = Object.fromEntries(leaves) as Record<ValidationLabel, ValidationLabelMetric>
  const sum = (field: 'tp' | 'fp' | 'tn' | 'fn') =>
    VALIDATION_LABELS.reduce((total, label) => total + byLabel[label][field], 0)
  const microCounts: CountTuple = [sum('tp'), sum('fp'), sum('tn'), sum('fn')]
  return {
    ...byLabel,
    macro: {
      precision: VALIDATION_LABELS.reduce((total, label) => total + byLabel[label].precision, 0) / 5,
      recall: VALIDATION_LABELS.reduce((total, label) => total + byLabel[label].recall, 0) / 5,
      f1: VALIDATION_LABELS.reduce((total, label) => total + byLabel[label].f1, 0) / 5,
      auroc: 0.93,
      auprc: 0.82,
      valid_ranking_labels: 5,
    },
    micro: validationLeaf(microCounts),
  }
}

function validationGroup(hyp: CountTuple): ValidationGroup {
  return makeGroup(hyp, BASE_COUNTS)
}

function testGroup(hyp: CountTuple): ValidationGroup {
  return makeGroup(hyp, TEST_BASE_COUNTS)
}

function validationBundle(): ValidationMetricsBundle {
  return {
    metrics: {
      val: {
        cnn: {
          fixed: validationGroup(BASE_COUNTS.HYP),
          tuned: validationGroup([123, 58, 1820, 145]),
        },
        cnn_weighted: {
          fixed: validationGroup([100, 60, 1818, 168]),
          tuned: validationGroup([128, 70, 1808, 140]),
        },
      },
    },
    thresholds: {
      split: 'val',
      labels: [...VALIDATION_LABELS],
      thresholds: {
        cnn: [0.5, 0.35, 0.6, 0.7, 0.4],
        cnn_weighted: [0.5, 0.3, 0.55, 0.65, 0.35],
      },
    },
    manifest: {
      split: 'val',
      sample_count: 2146,
      labels: [...VALIDATION_LABELS],
      sha256: Object.fromEntries(
        VALIDATION_MANIFEST_SHA_KEYS.map((key) => [key, '0'.repeat(64)]),
      ),
    },
  }
}

function testBundle(): TestMetricsBundle {
  return {
    metrics: {
      test: {
        cnn: {
          fixed: testGroup([83, 38, 1852, 185]),
          tuned: testGroup([123, 58, 1832, 145]),
        },
        cnn_weighted: {
          fixed: testGroup([100, 60, 1830, 168]),
          tuned: testGroup([128, 70, 1820, 140]),
        },
      },
    },
    thresholds: {
      split: 'val',
      labels: [...VALIDATION_LABELS],
      thresholds: {
        cnn: [0.5, 0.35, 0.6, 0.7, 0.4],
        cnn_weighted: [0.5, 0.3, 0.55, 0.65, 0.35],
      },
    },
    manifest: {
      split: 'test',
      sample_count: TEST_SAMPLE_COUNT,
      labels: [...VALIDATION_LABELS],
      freeze_sha256: FROZEN_DAY04_MANIFEST_SHA256,
      sha256: {
        'metrics.json': '0'.repeat(64),
        'thresholds.json': '0'.repeat(64),
      },
      inference_sha256: '0'.repeat(64),
    },
  }
}

test('验证集对照按比较后减比较前计算漏报误报与真实门槛', () => {
  const bundle = validationBundle()

  const cnnThreshold = buildValidationComparison(
    bundle.metrics,
    bundle.thresholds,
    'cnn-threshold',
    'HYP',
  )
  assert.equal(cnnThreshold.before.id, 'A1')
  assert.equal(cnnThreshold.after.id, 'A2')
  assert.equal(cnnThreshold.beforeThreshold, 0.5)
  assert.equal(cnnThreshold.afterThreshold, 0.4)
  assert.deepEqual(
    cnnThreshold.changes.map((change) => [change.before, change.after, change.delta]),
    [
      [185, 145, -40],
      [38, 58, 20],
    ],
  )
  assert.equal(cnnThreshold.maxCount, 185)
  assert.equal(
    cnnThreshold.summary,
    '漏报净减少 40 条，误报净增加 20 条',
  )

  const weightedThreshold = buildValidationComparison(
    bundle.metrics,
    bundle.thresholds,
    'weighted-threshold',
    'HYP',
  )
  assert.equal(weightedThreshold.before.id, 'B1')
  assert.equal(weightedThreshold.after.id, 'B2')
  assert.equal(weightedThreshold.beforeThreshold, 0.5)
  assert.equal(weightedThreshold.afterThreshold, 0.35)
  assert.deepEqual(
    weightedThreshold.changes.map((change) => change.delta),
    [-28, 10],
  )

  const training = buildValidationComparison(
    bundle.metrics,
    bundle.thresholds,
    'training',
    'HYP',
  )
  assert.equal(training.before.id, 'A1')
  assert.equal(training.after.id, 'B1')
  assert.equal(training.beforeThreshold, 0.5)
  assert.equal(training.afterThreshold, 0.5)
  assert.deepEqual(training.changes.map((change) => change.delta), [-17, 22])
  assert.equal(training.summary, '漏报净减少 17 条，误报净增加 22 条')

  const mi = buildValidationComparison(
    bundle.metrics,
    bundle.thresholds,
    'weighted-threshold',
    'MI',
  )
  assert.equal(mi.beforeThreshold, 0.5)
  assert.equal(mi.afterThreshold, 0.3)
})

test('差值为零时写持平，条形在零刻度下不产生非有限值', () => {
  const bundle = validationBundle()
  const cd = buildValidationComparison(
    bundle.metrics,
    bundle.thresholds,
    'cnn-threshold',
    'CD',
  )
  assert.deepEqual(cd.changes.map((change) => change.delta), [0, 0])
  assert.equal(cd.summary, '漏报持平，误报持平')
  assert.equal(formatDeltaValue(0), '持平')
  assert.equal(formatDeltaValue(4), '+4')
  assert.equal(formatDeltaValue(-3), '−3')
  assert.equal(describeCountChange('漏报', 0), '漏报持平')
  assert.equal(barPercent(0, 0), 0)
  assert.ok(Number.isFinite(barPercent(0, 0)))
  assert.equal(barPercent(185, 185), 100)
  assert.ok(Math.abs(barPercent(145, 185) - 78.378378) < 0.001)
})

test('验证集指标格式保持六位，门槛格式不丢失原值', () => {
  assert.equal(formatMetric(0.3097011), '0.309701')
  assert.equal(formatThreshold(0.5), '0.50')
  assert.equal(formatThreshold(0.35), '0.35')
  assert.equal(formatThreshold(0.355), '0.355')
  assert.equal(formatCount(2146), '2,146')
  assert.equal(formatCount(185), '185')
})

test('验证集接口响应必须包含完整四组和门槛结构', () => {
  const bundle = validationBundle()
  assert.deepEqual(validateMetricsPayload(bundle), bundle)

  const reversed = structuredClone(bundle)
  reversed.thresholds.labels = [...reversed.thresholds.labels].reverse()
  assert.throws(() => validateMetricsPayload(reversed))

  const missingModel = structuredClone(bundle)
  delete (missingModel.metrics.val as Record<string, unknown>).cnn_weighted
  assert.throws(() => validateMetricsPayload(missingModel))

  const outOfRange = structuredClone(bundle)
  ;(outOfRange.metrics.val.cnn.fixed.HYP as ValidationLabelMetric).auroc = 1.2
  assert.throws(() => validateMetricsPayload(outOfRange))

  const badCount = validationBundle()
  badCount.metrics.val.cnn.fixed.NORM.fn += 1
  assert.throws(() => validateMetricsPayload(badCount))

  const badMicro = validationBundle()
  badMicro.metrics.val.cnn.fixed.micro.fn += 1
  assert.throws(() => validateMetricsPayload(badMicro))

  const missingModelHash = validationBundle()
  delete missingModelHash.manifest.sha256['cnn/val.csv']
  assert.throws(() => validateMetricsPayload(missingModelHash))
})

test('正式测试集对照使用 test 数据和验证集冻结门槛', () => {
  const bundle = testBundle()
  assert.equal(sampleCountForSplit('val'), 2146)
  assert.equal(sampleCountForSplit('test'), TEST_SAMPLE_COUNT)
  assert.equal(sampleCountForSplit('test'), 2158)
  assert.equal(microCountForSplit('val'), 10730)
  assert.equal(microCountForSplit('test'), TEST_MICRO_COUNT)
  assert.equal(microCountForSplit('test'), 10790)

  const comparison = buildValidationComparison(
    bundle.metrics,
    bundle.thresholds,
    'cnn-threshold',
    'HYP',
    'test',
  )
  assert.equal(comparison.before.id, 'A1')
  assert.equal(comparison.after.id, 'A2')
  assert.equal(comparison.beforeThreshold, 0.5)
  assert.equal(comparison.afterThreshold, 0.4)
  assert.deepEqual(
    comparison.changes.map((change) => [
      change.before,
      change.after,
      change.delta,
    ]),
    [
      [185, 145, -40],
      [38, 58, 20],
    ],
  )
  assert.equal(
    comparison.summary,
    '漏报净减少 40 条，误报净增加 20 条',
  )

  const cd = buildValidationComparison(
    bundle.metrics,
    bundle.thresholds,
    'cnn-threshold',
    'CD',
    'test',
  )
  assert.deepEqual(cd.changes.map((change) => change.delta), [0, 0])
  assert.equal(cd.summary, '漏报持平，误报持平')
})

test('正式测试接口必须包含 test 指标与固定清单字段', () => {
  const bundle = testBundle()
  assert.deepEqual(validateTestMetricsPayload(bundle), bundle)
  assert.throws(() => validateMetricsPayload(bundle))
  assert.throws(() => validateTestMetricsPayload(validationBundle()))

  const badSample = structuredClone(bundle)
  badSample.manifest.sample_count = 2146
  assert.throws(() => validateTestMetricsPayload(badSample))

  const badFreeze = structuredClone(bundle)
  badFreeze.manifest.freeze_sha256 = 'c'.repeat(64)
  assert.throws(() => validateTestMetricsPayload(badFreeze))

  const badInference = structuredClone(bundle)
  badInference.manifest.inference_sha256 = 'A'.repeat(64)
  assert.throws(() => validateTestMetricsPayload(badInference))

  const badThresholds = structuredClone(bundle)
  ;(badThresholds.thresholds as unknown as { split: string }).split = 'test'
  assert.throws(() => validateTestMetricsPayload(badThresholds))

  const badCount = structuredClone(bundle)
  badCount.metrics.test.cnn.fixed.HYP.fn -= 1
  assert.throws(() => validateTestMetricsPayload(badCount))

  const badMicro = structuredClone(bundle)
  badMicro.metrics.test.cnn.fixed.micro.fn += 1
  assert.throws(() => validateTestMetricsPayload(badMicro))
})

test('结果接口按集合请求，测试集合使用 split=test', async () => {
  const originalFetch = globalThis.fetch
  const calls: string[] = []
  try {
    globalThis.fetch = (async (input: RequestInfo | URL) => {
      calls.push(String(input))
      const bundle = calls.length === 1 ? testBundle() : validationBundle()
      return new Response(JSON.stringify(bundle), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    }) as typeof fetch
    assert.deepEqual(await fetchResultsMetrics('test'), testBundle())
    assert.deepEqual(await fetchResultsMetrics('val'), validationBundle())
    assert.deepEqual(calls, ['/api/metrics?split=test', '/api/metrics'])
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('样本页按模式标明训练记录、验证集或数据源', () => {
  assert.equal(sampleDatasetLabel('inference'), '验证集')
  assert.equal(sampleDatasetLabel('browse'), '训练记录')
  assert.equal(sampleDatasetLabel(null), '真实记录')
  assert.equal(sampleDatasetLabel(undefined), '真实记录')
})
