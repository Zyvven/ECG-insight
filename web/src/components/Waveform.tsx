import { useMemo } from 'react'
import { buildWavePath } from '../lib/ecg'

interface WaveformProps {
  recordIndex: number
  leadIndex: number
  fromSeconds: number
  durationSeconds: number
  scale: number
  color: string
  strokeWidth: number
}

export function Waveform({
  recordIndex,
  leadIndex,
  fromSeconds,
  durationSeconds,
  scale,
  color,
  strokeWidth,
}: WaveformProps) {
  const path = useMemo(
    () => buildWavePath(recordIndex, leadIndex, fromSeconds, durationSeconds, scale),
    [recordIndex, leadIndex, fromSeconds, durationSeconds, scale],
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
