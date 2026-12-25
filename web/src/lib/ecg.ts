export const LEADS = [
  'I',
  'II',
  'III',
  'aVR',
  'aVL',
  'aVF',
  'V1',
  'V2',
  'V3',
  'V4',
  'V5',
  'V6',
] as const

export const DEFAULT_LEAD_INDEX = 1
export const DEFAULT_START = 1.8
export const SIGNAL_DURATION_SECONDS = 10
export const SAMPLE_RATE_HZ = 100
export const SAMPLE_COUNT = SIGNAL_DURATION_SECONDS * SAMPLE_RATE_HZ
export const DURATION_OPTIONS = [2, 4, 10] as const
export type DurationSeconds = (typeof DURATION_OPTIONS)[number]
export const DEFAULT_DURATION: DurationSeconds = 4

const PEAKS = [
  0.32, 1.18, 2.03, 2.84, 3.71, 4.55, 5.36, 6.2, 7.09, 7.94, 8.76, 9.62,
]
const AMPLITUDES = [0.71, 1, 0.52, -0.8, 0.37, 0.66, 0.19, 0.4, 0.76, 1, 0.89, 0.69]
const DIPS = [0.14, 0.22, 0.24, -0.17, 0.16, 0.18, 0.86, 0.76, 0.49, 0.21, 0.08, 0.04]

const waveformCache = new Map<number, number[]>()

export interface WaveformWindow {
  startIndex: number
  pointCount: number
  endIndex: number
  lastIndex: number
}

export interface WaveformSegment extends WaveformWindow {
  values: number[]
}

export function resolveWaveformWindow(
  fromSeconds: number,
  durationSeconds: number,
  totalSamples = SAMPLE_COUNT,
): WaveformWindow {
  const requestedStart = Math.round(fromSeconds * SAMPLE_RATE_HZ)
  const requestedCount = Math.max(0, Math.round(durationSeconds * SAMPLE_RATE_HZ))
  const startIndex = Math.min(Math.max(requestedStart, 0), totalSamples)
  const pointCount = Math.min(requestedCount, totalSamples - startIndex)
  const endIndex = startIndex + pointCount

  return {
    startIndex,
    pointCount,
    endIndex,
    lastIndex: pointCount > 0 ? endIndex - 1 : -1,
  }
}

export function clampWindowStart(startSeconds: number, durationSeconds: number): number {
  const maxStart = Math.max(0, SIGNAL_DURATION_SECONDS - durationSeconds)
  const rounded = Math.round(startSeconds * 10) / 10
  return Math.min(maxStart, Math.max(0, rounded))
}

export function displayScaleForSignals(
  signals: readonly (readonly number[])[],
  maxScale = 42,
): number {
  let maxAbs = 0
  for (const values of signals) {
    for (const value of values) {
      if (!Number.isFinite(value)) continue
      const magnitude = Math.abs(value)
      if (magnitude > maxAbs) maxAbs = magnitude
    }
  }
  if (maxAbs <= 0) return maxScale
  return Math.min(maxScale, 40 / maxAbs)
}

/**
 * Deterministic synthetic waveform shared by the main plot, overview and lead thumbnails.
 * Mirrors the offline design reference; no real patient data is involved.
 */
export function waveformValues(recordIndex: number, leadIndex: number): number[] {
  const cacheKey = recordIndex * LEADS.length + leadIndex
  const cached = waveformCache.get(cacheKey)
  if (cached) return cached

  const peaks = PEAKS.map((x, k) => x + recordIndex * 0.034 * Math.cos(k))
  const amplitude = AMPLITUDES[leadIndex]
  const dip = DIPS[leadIndex]
  const values: number[] = []

  for (let k = 0; k < SAMPLE_COUNT; k += 1) {
    const t = k * 0.01
    let value =
      0.021 * Math.sin(3 * t + leadIndex) +
      0.012 * Math.sin(8.9 * t) +
      0.006 * Math.sin(62 * t + recordIndex) +
      0.004 * Math.sin(148 * t + leadIndex) +
      0.003 * Math.cos(232 * t)

    for (let n = 0; n < peaks.length; n += 1) {
      const x = t - peaks[n]
      if (x < -0.31 || x > 0.55) continue
      const gaussian = (mean: number, sigma: number) =>
        Math.exp(-0.5 * ((x - mean) / sigma) ** 2)
      value +=
        (1 + 0.044 * Math.cos(n + leadIndex)) *
        (amplitude *
          (0.113 * gaussian(-0.167, 0.031) -
            0.115 * gaussian(-0.029, 0.01) +
            gaussian(0, 0.011) +
            0.052 * gaussian(0.098, 0.056)) -
          dip * gaussian(0.032, 0.014) +
          (leadIndex === 6 ? -0.14 : amplitude * 0.245) *
            gaussian(0.264 + 0.003 * recordIndex, 0.063))
    }

    values.push(value)
  }

  waveformCache.set(cacheKey, values)
  return values
}

export function waveformSegment(
  recordIndex: number,
  leadIndex: number,
  fromSeconds: number,
  durationSeconds: number,
): WaveformSegment {
  const values = waveformValues(recordIndex, leadIndex)
  const window = resolveWaveformWindow(fromSeconds, durationSeconds, values.length)
  return {
    ...window,
    values: values.slice(window.startIndex, window.endIndex),
  }
}

export function buildWavePathFromValues(
  values: readonly number[],
  fromSeconds: number,
  durationSeconds: number,
  scale: number,
): string {
  const { startIndex, pointCount } = resolveWaveformWindow(
    fromSeconds,
    durationSeconds,
    values.length,
  )
  if (pointCount <= 0) return ''

  let path = ''
  for (let j = 0; j < pointCount; j += 1) {
    const x = pointCount === 1 ? 0 : (1000 * j) / (pointCount - 1)
    const y = 57 - values[startIndex + j] * scale
    path += `${j === 0 ? 'M' : 'L'}${x.toFixed(2)} ${y.toFixed(2)}`
  }
  return path
}

export function buildWavePath(
  recordIndex: number,
  leadIndex: number,
  fromSeconds: number,
  durationSeconds: number,
  scale: number,
): string {
  return buildWavePathFromValues(
    waveformValues(recordIndex, leadIndex),
    fromSeconds,
    durationSeconds,
    scale,
  )
}
