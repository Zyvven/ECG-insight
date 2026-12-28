import type {
  MetricsSplit,
  ResultsMetricsFile,
  ValidationExperimentId,
  ValidationLabel,
  ValidationModel,
  ValidationRule,
  ValidationThresholdsFile,
} from '../types'

export const VALIDATION_LABELS: readonly ValidationLabel[] = [
  'NORM',
  'MI',
  'STTC',
  'CD',
  'HYP',
]
export const VALIDATION_MODELS: readonly ValidationModel[] = [
  'cnn',
  'cnn_weighted',
]
export const VALIDATION_RULES: readonly ValidationRule[] = ['fixed', 'tuned']
export const FIXED_THRESHOLD = 0.5
export const VALIDATION_SAMPLE_COUNT = 2146
export const VALIDATION_MICRO_COUNT = 10730
export const TEST_SAMPLE_COUNT = 2158
export const TEST_MICRO_COUNT = 10790
export const FROZEN_DAY04_MANIFEST_SHA256 =
  'd0b1209766b48b18ec10eb3bacc8a516e4309a5af52e3fb1e2add0daa74f50a7'

export function sampleCountForSplit(split: MetricsSplit): number {
  return split === 'test' ? TEST_SAMPLE_COUNT : VALIDATION_SAMPLE_COUNT
}

export function microCountForSplit(split: MetricsSplit): number {
  return split === 'test' ? TEST_MICRO_COUNT : VALIDATION_MICRO_COUNT
}

export interface ValidationExperimentDefinition {
  id: ValidationExperimentId
  model: ValidationModel
  rule: ValidationRule
  trainingLabel: string
  ruleLabel: string
}

export const VALIDATION_EXPERIMENTS: readonly ValidationExperimentDefinition[] = [
  {
    id: 'A1',
    model: 'cnn',
    rule: 'fixed',
    trainingLabel: '普通训练',
    ruleLabel: '固定门槛',
  },
  {
    id: 'A2',
    model: 'cnn',
    rule: 'tuned',
    trainingLabel: '普通训练',
    ruleLabel: '验证集自选门槛',
  },
  {
    id: 'B1',
    model: 'cnn_weighted',
    rule: 'fixed',
    trainingLabel: '加权训练',
    ruleLabel: '固定门槛',
  },
  {
    id: 'B2',
    model: 'cnn_weighted',
    rule: 'tuned',
    trainingLabel: '加权训练',
    ruleLabel: '验证集自选门槛',
  },
]

export type ValidationComparisonId =
  | 'cnn-threshold'
  | 'weighted-threshold'
  | 'training'

export interface ValidationComparisonDefinition {
  id: ValidationComparisonId
  label: string
  before: ValidationExperimentId
  after: ValidationExperimentId
}

export const VALIDATION_COMPARISONS: readonly ValidationComparisonDefinition[] = [
  {
    id: 'cnn-threshold',
    label: '普通模型换门槛',
    before: 'A1',
    after: 'A2',
  },
  {
    id: 'weighted-threshold',
    label: '加权模型换门槛',
    before: 'B1',
    after: 'B2',
  },
  {
    id: 'training',
    label: '固定 0.50 换训练方式',
    before: 'A1',
    after: 'B1',
  },
]

export interface ValidationComparisonChange {
  key: 'fn' | 'fp'
  name: '漏报' | '误报'
  before: number
  after: number
  delta: number
}

export interface ValidationComparisonResult {
  comparison: ValidationComparisonDefinition
  label: ValidationLabel
  before: ValidationExperimentDefinition
  after: ValidationExperimentDefinition
  beforeThreshold: number
  afterThreshold: number
  changes: [ValidationComparisonChange, ValidationComparisonChange]
  maxCount: number
  summary: string
}

export function getValidationExperiment(
  id: ValidationExperimentId,
): ValidationExperimentDefinition {
  const experiment = VALIDATION_EXPERIMENTS.find((item) => item.id === id)
  if (!experiment) throw new Error(`未知实验：${id}`)
  return experiment
}

export function getValidationComparison(
  id: ValidationComparisonId,
): ValidationComparisonDefinition {
  const comparison = VALIDATION_COMPARISONS.find((item) => item.id === id)
  if (!comparison) throw new Error(`未知对照：${id}`)
  return comparison
}

export function validationLabelIndex(label: ValidationLabel): number {
  const index = VALIDATION_LABELS.indexOf(label)
  if (index < 0) throw new Error(`未知标签：${label}`)
  return index
}

function metricsGroupsForSplit(
  metrics: ResultsMetricsFile,
  split: MetricsSplit,
) {
  if (split === 'val') {
    if (!('val' in metrics)) throw new Error('缺少验证集汇总')
    return metrics.val
  }
  if (!('test' in metrics)) throw new Error('缺少正式测试集汇总')
  return metrics.test
}

export function getValidationGroup(
  metrics: ResultsMetricsFile,
  experiment: ValidationExperimentDefinition,
  split: MetricsSplit = 'val',
) {
  return metricsGroupsForSplit(metrics, split)[experiment.model][experiment.rule]
}

export function thresholdForExperiment(
  thresholds: ValidationThresholdsFile,
  experiment: ValidationExperimentDefinition,
  label: ValidationLabel,
): number {
  if (experiment.rule === 'fixed') return FIXED_THRESHOLD
  return thresholds.thresholds[experiment.model][validationLabelIndex(label)]
}

export function formatMetric(value: number): string {
  return value.toFixed(6)
}

export function formatThreshold(value: number): string {
  if (Math.abs(value * 100 - Math.round(value * 100)) < 1e-9) {
    return value.toFixed(2)
  }
  return value.toString()
}

export function formatCount(value: number): string {
  return value.toLocaleString('en-US')
}

export function describeCountChange(
  name: '漏报' | '误报',
  delta: number,
): string {
  if (delta === 0) return `${name}持平`
  return `${name}净${delta > 0 ? '增加' : '减少'} ${Math.abs(delta)} 条`
}

export function formatDeltaValue(delta: number): string {
  if (delta === 0) return '持平'
  return `${delta > 0 ? '+' : '−'}${formatCount(Math.abs(delta))}`
}

export function barPercent(value: number, max: number): number {
  if (
    !Number.isFinite(value) ||
    !Number.isFinite(max) ||
    value <= 0 ||
    max <= 0
  ) {
    return 0
  }
  return Math.min(100, (value / max) * 100)
}

export function buildValidationComparison(
  metrics: ResultsMetricsFile,
  thresholds: ValidationThresholdsFile,
  comparisonId: ValidationComparisonId,
  label: ValidationLabel,
  split: MetricsSplit = 'val',
): ValidationComparisonResult {
  const comparison = getValidationComparison(comparisonId)
  const before = getValidationExperiment(comparison.before)
  const after = getValidationExperiment(comparison.after)
  const beforeMetric = getValidationGroup(metrics, before, split)[label]
  const afterMetric = getValidationGroup(metrics, after, split)[label]
  const fn: ValidationComparisonChange = {
    key: 'fn',
    name: '漏报',
    before: beforeMetric.fn,
    after: afterMetric.fn,
    delta: afterMetric.fn - beforeMetric.fn,
  }
  const fp: ValidationComparisonChange = {
    key: 'fp',
    name: '误报',
    before: beforeMetric.fp,
    after: afterMetric.fp,
    delta: afterMetric.fp - beforeMetric.fp,
  }
  const changes: [ValidationComparisonChange, ValidationComparisonChange] = [
    fn,
    fp,
  ]
  return {
    comparison,
    label,
    before,
    after,
    beforeThreshold: thresholdForExperiment(thresholds, before, label),
    afterThreshold: thresholdForExperiment(thresholds, after, label),
    changes,
    maxCount: Math.max(
      fn.before,
      fn.after,
      fp.before,
      fp.after,
    ),
    summary: `${describeCountChange('漏报', fn.delta)}，${describeCountChange(
      '误报',
      fp.delta,
    )}`,
  }
}
