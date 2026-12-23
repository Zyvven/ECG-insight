import { JudgmentList } from '../components/JudgmentList'
import { SignalViewer } from '../components/SignalViewer'
import { DEFAULT_RECORD_INDEX } from '../data'
import type { DemoRecord } from '../types'

interface SamplePageProps {
  records: DemoRecord[]
  labels: string[]
  fixedThresholds: number[]
  exampleThresholds: number[]
}

export function SamplePage({
  records,
  labels,
  fixedThresholds,
  exampleThresholds,
}: SamplePageProps) {
  const recordIndex = DEFAULT_RECORD_INDEX
  const record = records[recordIndex]

  return (
    <div className="work">
      <SignalViewer recordIndex={recordIndex} />
      <JudgmentList
        record={record}
        records={records}
        recordIndex={recordIndex}
        recordCount={records.length}
        labels={labels}
        fixedThresholds={fixedThresholds}
        exampleThresholds={exampleThresholds}
      />
    </div>
  )
}
