import type {
  MetricsSplit,
  ModelInfo,
  RealPrediction,
  RealSample,
  ResultsMetricsBundle,
  TestMetricsBundle,
  TestMetricsFile,
  ValidationGroup,
  ValidationLabel,
  ValidationLabelMetric,
  ValidationMetricsBundle,
  ValidationMetricsFile,
  ValidationMicroMetric,
  ValidationThresholdsFile,
} from '../types'
import {
  FROZEN_DAY04_MANIFEST_SHA256,
  TEST_MICRO_COUNT,
  TEST_SAMPLE_COUNT,
  VALIDATION_LABELS,
  VALIDATION_MICRO_COUNT,
  VALIDATION_MODELS,
  VALIDATION_RULES,
  VALIDATION_SAMPLE_COUNT,
} from './validationMetrics.ts'

const EXPECTED_LABELS = ['NORM', 'MI', 'STTC', 'CD', 'HYP'] as const
const EXPECTED_LEADS = 12
const EXPECTED_SAMPLES = 1000

export class ApiRequestError extends Error {
  readonly status: number | null

  constructor(message: string, status: number | null = null) {
    super(message)
    this.name = 'ApiRequestError'
    this.status = status
  }
}

export function isAbortError(error: unknown): boolean {
  return (
    error instanceof DOMException
      ? error.name === 'AbortError'
      : error instanceof Error && error.name === 'AbortError'
  )
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function validateIds(payload: unknown): number[] {
  if (
    !isRecord(payload) ||
    payload.source !== 'ptbxl' ||
    !Array.isArray(payload.ids)
  ) {
    throw new ApiRequestError('样本列表格式不正确。')
  }
  const ids = payload.ids
  if (
    ids.length !== 2 ||
    !ids.every(
      (id): id is number =>
        typeof id === 'number' && Number.isInteger(id) && id >= 0,
    ) ||
    !(ids[0] < ids[1])
  ) {
    throw new ApiRequestError('样本列表应返回两个升序整数编号。')
  }
  return [ids[0], ids[1]]
}

function validateSample(payload: unknown, expectedId: number): RealSample {
  if (!isRecord(payload)) {
    throw new ApiRequestError('样本详情格式不正确。')
  }
  if (
    payload.source !== 'ptbxl' ||
    payload.ecg_id !== expectedId ||
    payload.fs !== 100 ||
    payload.unit !== 'mV'
  ) {
    throw new ApiRequestError('样本来源、编号、采样率或单位不正确。')
  }

  const leads = payload.leads
  if (
    !Array.isArray(leads) ||
    leads.length !== EXPECTED_LEADS ||
    !leads.every(
      (lead): lead is string =>
        typeof lead === 'string' && lead.trim().length > 0,
    )
  ) {
    throw new ApiRequestError('样本导联数组不正确。')
  }

  const labels = payload.labels
  if (
    !Array.isArray(labels) ||
    labels.length !== EXPECTED_LABELS.length ||
    !labels.every((label, index) => label === EXPECTED_LABELS[index])
  ) {
    throw new ApiRequestError('样本标签数组不正确。')
  }

  const y = payload.y
  if (
    !Array.isArray(y) ||
    y.length !== EXPECTED_LABELS.length ||
    !y.every((value) => value === 0 || value === 1)
  ) {
    throw new ApiRequestError('样本真值数组不正确。')
  }

  const signal = payload.signal
  if (
    !Array.isArray(signal) ||
    signal.length !== EXPECTED_LEADS ||
    !signal.every(
      (row) =>
        Array.isArray(row) &&
        row.length === EXPECTED_SAMPLES &&
        row.every(
          (value) => typeof value === 'number' && Number.isFinite(value),
        ),
    )
  ) {
    throw new ApiRequestError('样本波形数组不正确。')
  }

  return {
    source: 'ptbxl',
    ecg_id: expectedId,
    fs: 100,
    unit: 'mV',
    leads: [...leads],
    signal: signal.map((row) => [...(row as number[])]),
    labels: [...EXPECTED_LABELS],
    y: [...y] as number[],
  }
}

export function validateModelInfo(payload: unknown): ModelInfo {
  if (!isRecord(payload) || payload.model !== 'cnn') {
    throw new ApiRequestError('模型信息格式不正确。')
  }
  if (payload.mode === 'browse') {
    if (payload.run !== null || payload.available !== false) {
      throw new ApiRequestError('浏览模式的模型状态不正确。')
    }
    return { mode: 'browse', model: 'cnn', run: null, available: false }
  }
  if (payload.mode === 'inference') {
    if (
      (payload.run !== 'smoke' && payload.run !== 'full') ||
      typeof payload.available !== 'boolean'
    ) {
      throw new ApiRequestError('推理模式的模型状态不正确。')
    }
    return {
      mode: 'inference',
      model: 'cnn',
      run: payload.run,
      available: payload.available,
    }
  }
  throw new ApiRequestError('模型模式不正确。')
}

export function validatePrediction(
  payload: unknown,
  expectedId: number,
): RealPrediction {
  if (!isRecord(payload)) {
    throw new ApiRequestError('预测结果格式不正确。')
  }
  if (
    payload.ecg_id !== expectedId ||
    payload.model_id !== 'cnn' ||
    (payload.run !== 'smoke' && payload.run !== 'full')
  ) {
    throw new ApiRequestError('预测来源、编号或模型不匹配。')
  }
  if (
    !Array.isArray(payload.labels) ||
    payload.labels.length !== EXPECTED_LABELS.length ||
    !payload.labels.every((label, index) => label === EXPECTED_LABELS[index])
  ) {
    throw new ApiRequestError('预测标签数组不正确。')
  }
  const p = payload.p
  if (
    !Array.isArray(p) ||
    p.length !== EXPECTED_LABELS.length ||
    !p.every(
      (value) =>
        typeof value === 'number' &&
        Number.isFinite(value) &&
        value >= 0 &&
        value <= 1,
    )
  ) {
    throw new ApiRequestError('预测分数数组不正确。')
  }
  const thresholds = payload.thresholds
  if (
    !Array.isArray(thresholds) ||
    thresholds.length !== EXPECTED_LABELS.length ||
    !thresholds.every((value) => value === 0.5)
  ) {
    throw new ApiRequestError('预测门槛应为固定 0.50。')
  }
  return {
    ecg_id: expectedId,
    model_id: 'cnn',
    run: payload.run,
    labels: [...EXPECTED_LABELS],
    p: [...p] as number[],
    thresholds: [...thresholds] as number[],
  }
}

function isValidationScore(value: unknown): value is number {
  return (
    typeof value === 'number' &&
    Number.isFinite(value) &&
    value >= 0 &&
    value <= 1
  )
}

function isNonNegativeInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0
}

function isValidationLabelArray(value: unknown): value is ValidationLabel[] {
  return (
    Array.isArray(value) &&
    value.length === VALIDATION_LABELS.length &&
    value.every((label, index) => label === VALIDATION_LABELS[index])
  )
}

function isLowerHex64(value: unknown): value is string {
  return typeof value === 'string' && /^[0-9a-f]{64}$/.test(value)
}

const MODEL_FILES = [
  'best.pt',
  'config.json',
  'normalization.json',
  'history.csv',
  'val.csv',
] as const
const MODEL_SHA_KEYS = ['cnn', 'cnn_weighted'].flatMap((model) =>
  MODEL_FILES.map((file) => `${model}/${file}`),
)
const VALIDATION_MANIFEST_SHA_KEYS = [
  'metrics.json',
  'thresholds.json',
  ...MODEL_SHA_KEYS,
]
const TEST_MANIFEST_SHA_KEYS = ['metrics.json', 'thresholds.json']
const VALIDATION_MANIFEST_KEYS = ['split', 'sample_count', 'labels', 'sha256']
const TEST_MANIFEST_KEYS = [
  'split',
  'sample_count',
  'labels',
  'freeze_sha256',
  'sha256',
  'inference_sha256',
]

function hasExactKeys(
  value: Record<string, unknown>,
  keys: readonly string[],
): boolean {
  return (
    Object.keys(value).length === keys.length &&
    keys.every((key) => key in value)
  )
}

function isExactSha256Map(
  value: unknown,
  keys: readonly string[],
): boolean {
  return (
    isRecord(value) &&
    hasExactKeys(value, keys) &&
    Object.values(value).every(isLowerHex64)
  )
}

function isValidationMetricLeaf(
  value: unknown,
  kind: 'class' | 'macro' | 'micro',
  countTotal: number | null = null,
): boolean {
  if (!isRecord(value)) return false
  if (
    !['auroc', 'auprc', 'precision', 'recall', 'f1'].every((field) =>
      isValidationScore(value[field]),
    )
  ) {
    return false
  }
  if (kind === 'macro') {
    return (
      value.valid_ranking_labels === undefined ||
      isNonNegativeInteger(value.valid_ranking_labels)
    )
  }
  if (
    !['tp', 'fp', 'tn', 'fn'].every((field) =>
      isNonNegativeInteger(value[field]),
    )
  ) {
    return false
  }
  if (countTotal !== null) {
    const counts = value as Record<string, number>
    if (
      counts.tp + counts.fp + counts.tn + counts.fn !== countTotal
    ) {
      return false
    }
  }
  return true
}

function isValidationGroup(
  value: unknown,
  sampleCount: number,
  microCount: number,
): value is ValidationGroup {
  if (!isRecord(value)) return false
  const labelCounts = { tp: 0, fp: 0, tn: 0, fn: 0 }
  for (const label of VALIDATION_LABELS) {
    if (
      !isValidationMetricLeaf(value[label], 'class', sampleCount)
    ) {
      return false
    }
    const leaf = value[label] as ValidationLabelMetric
    labelCounts.tp += leaf.tp
    labelCounts.fp += leaf.fp
    labelCounts.tn += leaf.tn
    labelCounts.fn += leaf.fn
  }
  if (!isValidationMetricLeaf(value.macro, 'macro')) return false
  if (!isValidationMetricLeaf(value.micro, 'micro', microCount)) return false
  const micro = value.micro as ValidationMicroMetric
  return (
    micro.tp === labelCounts.tp &&
    micro.fp === labelCounts.fp &&
    micro.tn === labelCounts.tn &&
    micro.fn === labelCounts.fn
  )
}

function isMetricsFileForSplit(
  value: unknown,
  split: MetricsSplit,
  sampleCount: number,
  microCount: number,
): boolean {
  if (!isRecord(value) || !hasExactKeys(value, [split])) return false
  const groups = value[split]
  if (!isRecord(groups) || !hasExactKeys(groups, VALIDATION_MODELS)) {
    return false
  }
  return VALIDATION_MODELS.every((model) => {
    const rules = groups[model]
    return (
      isRecord(rules) &&
      hasExactKeys(rules, VALIDATION_RULES) &&
      VALIDATION_RULES.every((rule) =>
        isValidationGroup(rules[rule], sampleCount, microCount),
      )
    )
  })
}

function isValidationMetricsFile(value: unknown): value is ValidationMetricsFile {
  return isMetricsFileForSplit(
    value,
    'val',
    VALIDATION_SAMPLE_COUNT,
    VALIDATION_MICRO_COUNT,
  )
}

function isTestMetricsFile(value: unknown): value is TestMetricsFile {
  return isMetricsFileForSplit(
    value,
    'test',
    TEST_SAMPLE_COUNT,
    TEST_MICRO_COUNT,
  )
}

function isValidationThresholdsFile(
  value: unknown,
): value is ValidationThresholdsFile {
  if (
    !isRecord(value) ||
    !hasExactKeys(value, ['split', 'labels', 'thresholds'])
  ) {
    return false
  }
  if (
    value.split !== 'val' ||
    !isValidationLabelArray(value.labels) ||
    !isRecord(value.thresholds)
  ) {
    return false
  }
  const thresholdMap = value.thresholds
  if (
    !isRecord(thresholdMap) ||
    !hasExactKeys(thresholdMap, VALIDATION_MODELS)
  ) {
    return false
  }
  return VALIDATION_MODELS.every((model) => {
    const thresholds = thresholdMap[model]
    return (
      Array.isArray(thresholds) &&
      thresholds.length === VALIDATION_LABELS.length &&
      thresholds.every(isValidationScore)
    )
  })
}

function isValidationManifest(value: unknown): boolean {
  return (
    isRecord(value) &&
    hasExactKeys(value, VALIDATION_MANIFEST_KEYS) &&
    value.split === 'val' &&
    value.sample_count === VALIDATION_SAMPLE_COUNT &&
    isValidationLabelArray(value.labels) &&
    isExactSha256Map(
      value.sha256,
      VALIDATION_MANIFEST_SHA_KEYS,
    )
  )
}

function isTestManifest(value: unknown): boolean {
  return (
    isRecord(value) &&
    hasExactKeys(value, TEST_MANIFEST_KEYS) &&
    value.split === 'test' &&
    value.sample_count === TEST_SAMPLE_COUNT &&
    isValidationLabelArray(value.labels) &&
    value.freeze_sha256 === FROZEN_DAY04_MANIFEST_SHA256 &&
    isExactSha256Map(value.sha256, TEST_MANIFEST_SHA_KEYS) &&
    isLowerHex64(value.inference_sha256)
  )
}

export function validateMetricsPayload(payload: unknown): ValidationMetricsBundle {
  if (!isRecord(payload)) {
    throw new ApiRequestError('验证结果格式不正确。')
  }
  if (
    !isValidationMetricsFile(payload.metrics) ||
    !isValidationThresholdsFile(payload.thresholds) ||
    !isValidationManifest(payload.manifest)
  ) {
    throw new ApiRequestError('验证结果格式不正确。')
  }
  return payload as unknown as ValidationMetricsBundle
}

export function validateTestMetricsPayload(payload: unknown): TestMetricsBundle {
  if (
    !isRecord(payload) ||
    !isTestMetricsFile(payload.metrics) ||
    !isValidationThresholdsFile(payload.thresholds) ||
    !isTestManifest(payload.manifest)
  ) {
    throw new ApiRequestError('正式测试结果格式不正确。')
  }
  return payload as unknown as TestMetricsBundle
}

async function errorMessageFromResponse(response: Response): Promise<ApiRequestError> {
  let message = `请求失败（HTTP ${response.status}）。`
  try {
    const payload: unknown = await response.json()
    if (
      isRecord(payload) &&
      typeof payload.error === 'string' &&
      payload.error.trim()
    ) {
      message = payload.error
    }
  } catch {
    // Use the status-based fallback above.
  }
  return new ApiRequestError(message, response.status)
}

interface RequestOptions {
  method?: 'GET' | 'POST'
  body?: unknown
  signal?: AbortSignal
}

async function requestJson(
  path: string,
  options: RequestOptions = {},
): Promise<unknown> {
  const { method = 'GET', body, signal } = options
  const headers: Record<string, string> = { Accept: 'application/json' }
  let serializedBody: string | undefined
  if (method === 'POST') {
    headers['Content-Type'] = 'application/json'
    serializedBody = JSON.stringify(body)
  }
  let response: Response
  try {
    response = await fetch(path, {
      method,
      headers,
      body: serializedBody,
      cache: 'no-store',
      signal,
    })
  } catch (error) {
    if (isAbortError(error)) throw error
    throw new ApiRequestError('无法连接本地数据接口，请确认 app.py 已启动。')
  }

  if (!response.ok) {
    throw await errorMessageFromResponse(response)
  }

  try {
    return await response.json()
  } catch (error) {
    if (isAbortError(error)) throw error
    throw new ApiRequestError('接口返回的内容无法解析。')
  }
}

export async function fetchRealSampleIds(signal?: AbortSignal): Promise<number[]> {
  return validateIds(await requestJson('/api/samples', { signal }))
}

export async function fetchRealSample(
  ecgId: number,
  signal?: AbortSignal,
): Promise<RealSample> {
  return validateSample(
    await requestJson(`/api/samples/${ecgId}`, { signal }),
    ecgId,
  )
}

export async function fetchModelInfo(signal?: AbortSignal): Promise<ModelInfo> {
  return validateModelInfo(await requestJson('/api/model', { signal }))
}

export async function predictRealSample(
  ecgId: number,
  signal?: AbortSignal,
): Promise<RealPrediction> {
  return validatePrediction(
    await requestJson('/api/predict', {
      method: 'POST',
      body: { ecg_id: ecgId },
      signal,
    }),
    ecgId,
  )
}

export async function fetchValidationMetrics(
  signal?: AbortSignal,
): Promise<ValidationMetricsBundle> {
  return validateMetricsPayload(
    await requestJson('/api/metrics', { signal }),
  )
}

export async function fetchResultsMetrics(
  split: MetricsSplit,
  signal?: AbortSignal,
): Promise<ResultsMetricsBundle> {
  const path = split === 'test' ? '/api/metrics?split=test' : '/api/metrics'
  const payload = await requestJson(path, { signal })
  return split === 'test'
    ? validateTestMetricsPayload(payload)
    : validateMetricsPayload(payload)
}
