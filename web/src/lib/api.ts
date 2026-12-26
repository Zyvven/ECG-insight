import type {
  ModelInfo,
  RealPrediction,
  RealSample,
  ValidationGroup,
  ValidationLabel,
  ValidationMetricsBundle,
  ValidationMetricsFile,
  ValidationThresholdsFile,
} from '../types'
import {
  VALIDATION_LABELS,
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

function isValidationMetricLeaf(
  value: unknown,
  kind: 'class' | 'macro' | 'micro',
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
  return ['tp', 'fp', 'tn', 'fn'].every((field) =>
    isNonNegativeInteger(value[field]),
  )
}

function isValidationGroup(value: unknown): value is ValidationGroup {
  if (!isRecord(value)) return false
  if (
    !VALIDATION_LABELS.every((label) =>
      isValidationMetricLeaf(value[label], 'class'),
    )
  ) {
    return false
  }
  return (
    isValidationMetricLeaf(value.macro, 'macro') &&
    isValidationMetricLeaf(value.micro, 'micro')
  )
}

function isValidationMetricsFile(value: unknown): value is ValidationMetricsFile {
  if (!isRecord(value) || !isRecord(value.val)) return false
  const val = value.val
  if (
    Object.keys(val).length !== VALIDATION_MODELS.length ||
    !VALIDATION_MODELS.every((model) => {
      const rules = val[model]
      return (
        isRecord(rules) &&
        Object.keys(rules).length === VALIDATION_RULES.length &&
        VALIDATION_RULES.every((rule) => isValidationGroup(rules[rule]))
      )
    })
  ) {
    return false
  }
  return true
}

function isValidationThresholdsFile(
  value: unknown,
): value is ValidationThresholdsFile {
  if (!isRecord(value)) return false
  if (
    value.split !== 'val' ||
    !isValidationLabelArray(value.labels) ||
    !isRecord(value.thresholds)
  ) {
    return false
  }
  const thresholdMap = value.thresholds
  return VALIDATION_MODELS.every((model) => {
    const thresholds = thresholdMap[model]
    return (
      Array.isArray(thresholds) &&
      thresholds.length === VALIDATION_LABELS.length &&
      thresholds.every(isValidationScore)
    )
  })
}

export function validateMetricsPayload(payload: unknown): ValidationMetricsBundle {
  if (!isRecord(payload)) {
    throw new ApiRequestError('验证结果格式不正确。')
  }
  if (
    !isValidationMetricsFile(payload.metrics) ||
    !isValidationThresholdsFile(payload.thresholds) ||
    !isRecord(payload.manifest)
  ) {
    throw new ApiRequestError('验证结果格式不正确。')
  }
  const manifest = payload.manifest
  if (
    manifest.split !== 'val' ||
    manifest.sample_count !== VALIDATION_SAMPLE_COUNT ||
    !isValidationLabelArray(manifest.labels) ||
    !isRecord(manifest.sha256) ||
    !Object.values(manifest.sha256).every(
      (digest) =>
        typeof digest === 'string' && /^[0-9a-f]{64}$/.test(digest),
    )
  ) {
    throw new ApiRequestError('验证结果格式不正确。')
  }
  return payload as unknown as ValidationMetricsBundle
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
