import { useMemo } from 'react'
import { RealSidebar } from '../components/RealSidebar'
import { SignalViewer } from '../components/SignalViewer'
import { StatusPanel } from '../components/StatusPanel'
import type { RealSamplesController } from '../hooks/useRealSamples'
import { displayScaleForSignals, type DurationSeconds } from '../lib/ecg'

interface RealSamplePageProps {
  real: RealSamplesController
  leadIndex: number
  onLeadChange: (leadIndex: number) => void
  duration: DurationSeconds
  onDurationChange: (duration: DurationSeconds) => void
  windowStart: number
  onWindowStartChange: (startSeconds: number) => void
}

export function RealSamplePage({
  real,
  leadIndex,
  onLeadChange,
  duration,
  onDurationChange,
  windowStart,
  onWindowStartChange,
}: RealSamplePageProps) {
  const { sample } = real
  const displayScale = useMemo(
    () => (sample ? displayScaleForSignals(sample.signal) : 42),
    [sample],
  )

  if (real.idsStatus === 'loading') {
    return (
      <StatusPanel
        title="正在读取真实样本…"
        message="从本机只读接口加载两条 PTB-XL 训练记录。"
      />
    )
  }

  if (real.idsStatus === 'error') {
    return (
      <StatusPanel
        title="无法读取真实样本"
        message={real.idsError ?? '真实样本列表暂不可用。'}
        hint="请确认本机已按 README 准备 data/ 下的两张表和两条记录文件，然后重试。也可以手动切换到“模拟演示”。"
        actionLabel="重试"
        onAction={real.retryIds}
      />
    )
  }

  const sampleReady = real.sampleStatus === 'ready' && sample !== null

  return (
    <div className="work">
      {sampleReady ? (
        <SignalViewer
          leads={sample.leads}
          signals={sample.signal}
          mainScale={displayScale}
          thumbnailScale={displayScale}
          metaText="100 Hz　 /　 10 s　 /　 真实记录 · mV"
          leadIndex={leadIndex}
          duration={duration}
          windowStart={windowStart}
          onLeadChange={onLeadChange}
          onDurationChange={onDurationChange}
          onWindowStartChange={onWindowStartChange}
        />
      ) : (
        <section className="scope realScopeState" aria-live="polite">
          <div className="realStateBody">
            {real.sampleStatus === 'error' ? (
              <>
                <strong>读取真实波形失败</strong>
                <p>{real.sampleError ?? '真实样本数据暂不可用。'}</p>
                <p className="realHint">
                  请确认 data/ 下已有对应的 .hea 与 .dat 文件，然后重试。
                </p>
                <button
                  className="retryButton"
                  type="button"
                  onClick={real.retrySample}
                >
                  重试
                </button>
              </>
            ) : (
              <>
                <strong>
                  正在读取真实记录
                  {real.selectedId !== null ? ` #${real.selectedId}` : ''}…
                </strong>
                <p>波形与参考标注来自本地只读接口。</p>
              </>
            )}
          </div>
        </section>
      )}
      <RealSidebar
        ids={real.ids}
        selectedId={real.selectedId}
        sample={sample}
        sampleStatus={real.sampleStatus}
        onSelect={real.selectId}
      />
    </div>
  )
}
