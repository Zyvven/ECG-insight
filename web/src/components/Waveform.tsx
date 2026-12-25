import { useMemo } from 'react'
import { buildWavePathFromValues } from '../lib/ecg'

interface WaveformProps {
  values: readonly number[]
  fromSeconds: number
  durationSeconds: number
  scale: number
  color: string
  strokeWidth: number
}

export function Waveform({
  values,
  fromSeconds,
  durationSeconds,
  scale,
  color,
  strokeWidth,
}: WaveformProps) {
  const path = useMemo(
    () => buildWavePathFromValues(values, fromSeconds, durationSeconds, scale),
    [values, fromSeconds, durationSeconds, scale],
  )

  return (
    <svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true">
      <path
        fill="none"
        stroke={color}
        strokeWidth={strokeWidth}
        vectorEffect="non-scaling-stroke"
        strokeLinejoin="round"
        d={path}
      />
    </svg>
  )
}
