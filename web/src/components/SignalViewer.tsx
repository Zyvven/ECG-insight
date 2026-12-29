import { useRef } from 'react'
import type { ChangeEvent, PointerEvent as ReactPointerEvent } from 'react'
import {
  DURATION_OPTIONS,
  SIGNAL_DURATION_SECONDS,
  type DurationSeconds,
} from '../lib/ecg'
import { Waveform } from './Waveform'

interface SignalViewerProps {
  leads: readonly string[]
  signals: readonly (readonly number[])[]
  mainScale: number
  thumbnailScale: number
  metaText: string
  datasetLabel: string
  leadIndex: number
  duration: DurationSeconds
  windowStart: number
  onLeadChange: (leadIndex: number) => void
  onDurationChange: (duration: DurationSeconds) => void
  onWindowStartChange: (startSeconds: number) => void
}

interface DragState {
  pointerId: number
  grabOffset: number
  left: number
  width: number
}

export function SignalViewer({
  leads,
  signals,
  mainScale,
  thumbnailScale,
  metaText,
  datasetLabel,
  leadIndex,
  duration,
  windowStart,
  onLeadChange,
  onDurationChange,
  onWindowStartChange,
}: SignalViewerProps) {
  const dragRef = useRef<DragState | null>(null)
  const maxStart = Math.max(0, SIGNAL_DURATION_SECONDS - duration)
  const start = Math.min(maxStart, Math.max(0, windowStart))
  const canMoveWindow = duration < SIGNAL_DURATION_SECONDS
  const activeLeadIndex = Math.min(
    Math.max(leadIndex, 0),
    Math.max(leads.length - 1, 0),
  )
  const activeValues = signals[activeLeadIndex] ?? []

  const handlePointerDown = (event: ReactPointerEvent<HTMLInputElement>) => {
    if (!canMoveWindow) return
    event.preventDefault()
    const input = event.currentTarget
    input.focus()
    const rect = input.getBoundingClientRect()
    if (rect.width <= 0) return

    const secondsAt = (clientX: number) =>
      ((clientX - rect.left) / rect.width) * SIGNAL_DURATION_SECONDS
    const pointerSeconds = secondsAt(event.clientX)
    const insideWindow = pointerSeconds >= start && pointerSeconds <= start + duration
    const grabOffset = insideWindow ? pointerSeconds - start : duration / 2

    dragRef.current = {
      pointerId: event.pointerId,
      grabOffset,
      left: rect.left,
      width: rect.width,
    }
    try {
      input.setPointerCapture(event.pointerId)
    } catch {
      // Pointer capture is an enhancement; dragging still works while inside the control.
    }
    onWindowStartChange(pointerSeconds - grabOffset)
  }

  const handlePointerMove = (event: ReactPointerEvent<HTMLInputElement>) => {
    const drag = dragRef.current
    if (!drag || drag.pointerId !== event.pointerId) return
    const pointerSeconds =
      ((event.clientX - drag.left) / drag.width) * SIGNAL_DURATION_SECONDS
    onWindowStartChange(pointerSeconds - drag.grabOffset)
  }

  const clearDrag = (event: ReactPointerEvent<HTMLInputElement>) => {
    if (dragRef.current?.pointerId === event.pointerId) {
      dragRef.current = null
    }
  }

  const handleRangeChange = (event: ChangeEvent<HTMLInputElement>) => {
    if (!canMoveWindow) return
    onWindowStartChange(Number(event.currentTarget.value))
  }

  return (
    <section className="scope">
      <div className="row between scopeTop">
        <h2>
          <i className="indicator" />
          心电波形
          <span className="signalDatasetLabel">{datasetLabel}</span>
        </h2>
        <div className="zoom">
          {DURATION_OPTIONS.map((seconds) => (
            <button
              key={seconds}
              type="button"
              aria-pressed={duration === seconds}
              onClick={() => onDurationChange(seconds)}
            >
              {seconds} s
            </button>
          ))}
        </div>
      </div>
      <div className="row meta tiny">{metaText}</div>
      <div className="grid">
        <Waveform
          values={activeValues}
          fromSeconds={start}
          durationSeconds={duration}
          scale={mainScale}
          color="#d2fd60"
          strokeWidth={2.2}
        />
        <div className="focus">
          {leads[activeLeadIndex] ?? ''}
          <small>导联</small>
        </div>
      </div>
      <div className="axis">
        {Array.from({ length: 6 }, (_, index) => (
          <span key={index}>{(start + (index * duration) / 5).toFixed(1)}s</span>
        ))}
      </div>
      <div className="scrubber">
        <Waveform
          values={activeValues}
          fromSeconds={0}
          durationSeconds={SIGNAL_DURATION_SECONDS}
          scale={mainScale}
          color="#9ca9a3"
          strokeWidth={1.2}
        />
        <div
          className="window"
          style={{ left: `${start * 10}%`, width: `${duration * 10}%` }}
        />
        <input
          className="range"
          type="range"
          aria-label="可视区起始秒数"
          aria-valuetext={`${start.toFixed(1)} 秒到 ${(start + duration).toFixed(1)} 秒`}
          min={0}
          max={maxStart}
          step={0.1}
          value={start}
          disabled={!canMoveWindow}
          onChange={handleRangeChange}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={clearDrag}
          onPointerCancel={clearDrag}
          onLostPointerCapture={clearDrag}
        />
      </div>
      <div className="leadHead row between">
        12 导联
        <small>选择导联查看波形</small>
      </div>
      <div className="leads">
        {leads.map((leadName, index) => (
          <button
            key={`${leadName}-${index}`}
            type="button"
            aria-pressed={index === activeLeadIndex}
            onClick={() => onLeadChange(index)}
          >
            {leadName}
            <Waveform
              values={signals[index] ?? []}
              fromSeconds={2.2}
              durationSeconds={1.74}
              scale={thumbnailScale}
              color={index === activeLeadIndex ? '#d2fd60' : '#b2c1bc'}
              strokeWidth={1.1}
            />
          </button>
        ))}
      </div>
    </section>
  )
}
