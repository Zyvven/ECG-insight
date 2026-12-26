import { useEffect, useState } from 'react'
import { EmptyState } from './components/EmptyState'
import { Footer } from './components/Footer'
import { TopBar } from './components/TopBar'
import { DEFAULT_RECORD_INDEX, demoData } from './data'
import { useRealSamples } from './hooks/useRealSamples'
import {
  clampWindowStart,
  DEFAULT_DURATION,
  DEFAULT_LEAD_INDEX,
  DEFAULT_START,
  type DurationSeconds,
} from './lib/ecg'
import { ResultsPage } from './pages/ResultsPage'
import { RealSamplePage } from './pages/RealSamplePage'
import { RealResultsPage } from './pages/RealResultsPage'
import { SamplePage } from './pages/SamplePage'
import type { DataMode, Page, ThresholdMode } from './types'

export default function App() {
  const [page, setPage] = useState<Page>('sample')
  const [dataMode, setDataMode] = useState<DataMode>('real')
  const [recordIndex, setRecordIndex] = useState(DEFAULT_RECORD_INDEX)
  const [thresholdMode, setThresholdMode] = useState<ThresholdMode>('example')
  const [leadIndex, setLeadIndex] = useState(DEFAULT_LEAD_INDEX)
  const [duration, setDuration] = useState<DurationSeconds>(DEFAULT_DURATION)
  const [windowStart, setWindowStart] = useState(DEFAULT_START)
  const { records, labels, thresholds } = demoData
  const recordCount = records.length
  const hasRecords = recordCount > 0
  const real = useRealSamples()

  useEffect(() => {
    window.scrollTo(0, 0)
  }, [page, dataMode])

  useEffect(() => {
    if (!hasRecords) {
      setRecordIndex(0)
    } else if (recordIndex >= recordCount) {
      setRecordIndex(recordCount - 1)
    }
  }, [hasRecords, recordCount, recordIndex])

  const selectRecord = (nextIndex: number) => {
    if (!hasRecords) return
    setRecordIndex(((nextIndex % recordCount) + recordCount) % recordCount)
  }

  const selectRecordFromResults = (nextIndex: number) => {
    selectRecord(nextIndex)
    setPage('sample')
  }

  const changeDuration = (nextDuration: DurationSeconds) => {
    const centeredStart = windowStart + (duration - nextDuration) / 2
    setDuration(nextDuration)
    setWindowStart(clampWindowStart(centeredStart, nextDuration))
  }

  const changeWindowStart = (nextStart: number) => {
    setWindowStart(clampWindowStart(nextStart, duration))
  }

  const navigate = (nextPage: Page) => {
    setPage(nextPage)
  }

  const changeDataMode = (nextMode: DataMode) => {
    if (nextMode === dataMode) return
    setPage('sample')
    setDataMode(nextMode)
  }

  return (
    <>
      <TopBar
        page={page}
        onNavigate={navigate}
        dataMode={dataMode}
        onDataModeChange={changeDataMode}
      />
      <main>
        {dataMode === 'real' ? (
          page === 'sample' ? (
            <RealSamplePage
              real={real}
              leadIndex={leadIndex}
              onLeadChange={setLeadIndex}
              duration={duration}
              onDurationChange={changeDuration}
              windowStart={windowStart}
              onWindowStartChange={changeWindowStart}
            />
          ) : (
            <RealResultsPage onBack={() => setPage('sample')} />
          )
        ) : page === 'sample' ? (
          hasRecords ? (
            <SamplePage
              records={records}
              labels={labels}
              fixedThresholds={thresholds.fixed}
              exampleThresholds={thresholds.example}
              recordIndex={recordIndex}
              onRecordChange={selectRecord}
              thresholdMode={thresholdMode}
              onThresholdModeChange={setThresholdMode}
              leadIndex={leadIndex}
              onLeadChange={setLeadIndex}
              duration={duration}
              onDurationChange={changeDuration}
              windowStart={windowStart}
              onWindowStartChange={changeWindowStart}
              onCompareAll={() => setPage('results')}
            />
          ) : (
            <EmptyState
              title="暂无可分析的样本"
              message="当前没有可用的模拟样本，页面不会保留上一条结果。"
            />
          )
        ) : hasRecords ? (
          <ResultsPage
            records={records}
            fixedThresholds={thresholds.fixed}
            exampleThresholds={thresholds.example}
            onSelectRecord={selectRecordFromResults}
            onBack={() => setPage('sample')}
          />
        ) : (
          <EmptyState
            title="暂无可展示的结果"
            message="当前没有可用的模拟样本，页面不会保留上一条结果。"
          />
        )}
      </main>
      <Footer dataMode={dataMode} />
    </>
  )
}
