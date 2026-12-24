import { RecordTable } from '../components/RecordTable'
import { ResultComparison } from '../components/ResultComparison'
import type { DemoRecord } from '../types'
import { Icon } from '../components/Icon'

interface ResultsPageProps {
  records: DemoRecord[]
  fixedThresholds: number[]
  exampleThresholds: number[]
  onSelectRecord: (index: number) => void
  onBack: () => void
}

export function ResultsPage({
  records,
  fixedThresholds,
  exampleThresholds,
  onSelectRecord,
  onBack,
}: ResultsPageProps) {
  return (
    <>
      <div className="resultTop row between">
        <div>
          <h1>实验结果</h1>
          <p>STTC　/　ST-T 改变　 ·　 {records.length} 条模拟记录</p>
        </div>
        <button type="button" onClick={onBack}>
          <Icon name="back" />
          返回样本分析
        </button>
      </div>
      <ResultComparison
        records={records}
        fixedThresholds={fixedThresholds}
        exampleThresholds={exampleThresholds}
      />
      <div className="row between recordTitle">
        <h2>逐条核对</h2>
        <span>点选编号，回看对应样本</span>
      </div>
      <RecordTable
        records={records}
        fixedThresholds={fixedThresholds}
        exampleThresholds={exampleThresholds}
        onSelectRecord={onSelectRecord}
      />
    </>
  )
}
