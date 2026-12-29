import { useMemo } from 'react'
import { JudgmentList } from '../components/JudgmentList'
import { SignalViewer } from '../components/SignalViewer'
import { LEADS, waveformValues, type DurationSeconds } from '../lib/ecg'
import type { DemoRecord, ThresholdMode } from '../types'

interface SamplePageProps {
  records: DemoRecord[]
  labels: string[]
  fixedThresholds: number[]
  exampleThresholds: number[]
  recordIndex: number
  onRecordChange: (index: number) => void
  thresholdMode: ThresholdMode
  onThresholdModeChange: (mode: ThresholdMode) => void
  leadIndex: number
  onLeadChange: (leadIndex: number) => void
  duration: DurationSeconds
  onDurationChange: (duration: DurationSeconds) => void
  windowStart: number
  onWindowStartChange: (startSeconds: number) => void
  onCompareAll: () => void
}

export function SamplePage({
  records,
  labels,
  fixedThresholds,
  exampleThresholds,
  recordIndex,
  onRecordChange,
  thresholdMode,
  onThresholdModeChange,
  leadIndex,
  onLeadChange,
  duration,
  onDurationChange,
  windowStart,
  onWindowStartChange,
  onCompareAll,
}: SamplePageProps) {
  const simulationSignals = useMemo(
    () => LEADS.map((_, leadIndex) => waveformValues(recordIndex, leadIndex)),
    [recordIndex],
  )
  const record = records[recordIndex]
  if (!record) return null

  return (
    <div className="work">
      <SignalViewer
        leads={LEADS}
        signals={simulationSignals}
        mainScale={42}
        thumbnailScale={40}
        metaText="100 Hz　 /　 10 s　 /　 合成示意"
        datasetLabel="教学模拟"
        leadIndex={leadIndex}
        duration={duration}
        windowStart={windowStart}
        onLeadChange={onLeadChange}
        onDurationChange={onDurationChange}
        onWindowStartChange={onWindowStartChange}
      />
      <JudgmentList
        record={record}
        records={records}
        recordIndex={recordIndex}
        labels={labels}
        fixedThresholds={fixedThresholds}
        exampleThresholds={exampleThresholds}
        thresholdMode={thresholdMode}
        onThresholdModeChange={onThresholdModeChange}
        onRecordChange={onRecordChange}
        onCompareAll={onCompareAll}
      />
    </div>
  )
}
