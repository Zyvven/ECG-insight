import { DEFAULT_DURATION, DEFAULT_LEAD_INDEX, DEFAULT_START, LEADS } from '../lib/ecg'
import { Waveform } from './Waveform'

interface SignalViewerProps {
  recordIndex: number
}

const DURATION_OPTIONS = [2, 4, 10]

export function SignalViewer({ recordIndex }: SignalViewerProps) {
  const leadIndex = DEFAULT_LEAD_INDEX
  const duration = DEFAULT_DURATION
  const start = DEFAULT_START

  return (
    <section className="scope">
      <div className="row between scopeTop">
        <h2>
          <i className="indicator" />
          心电波形
        </h2>
        <div className="zoom">
          {DURATION_OPTIONS.map((seconds) => (
            <button
              key={seconds}
              type="button"
              aria-pressed={duration === seconds}
              disabled
              title="第二轮开放：切换观察窗"
            >
              {seconds} s
            </button>
          ))}
        </div>
      </div>
      <div className="row meta tiny">100 Hz　 /　 10 s　 /　 合成示意</div>
      <div className="grid">
        <Waveform
          recordIndex={recordIndex}
          leadIndex={leadIndex}
          fromSeconds={start}
          durationSeconds={duration}
          scale={42}
          color="#d2fd60"
          strokeWidth={2.2}
        />
        <div className="focus">
          {LEADS[leadIndex]}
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
          recordIndex={recordIndex}
          leadIndex={leadIndex}
          fromSeconds={0}
          durationSeconds={10}
          scale={42}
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
          min="0"
          max="6"
          step="0.1"
          defaultValue={start}
          disabled
        />
      </div>
      <div className="leadHead row between">
        12 导联
        <small>选择导联查看波形</small>
      </div>
      <div className="leads">
        {LEADS.map((leadName, index) => (
          <button
            key={leadName}
            type="button"
            aria-pressed={index === leadIndex}
            disabled
            title="第二轮开放：切换导联"
          >
            {leadName}
            <Waveform
              recordIndex={recordIndex}
              leadIndex={index}
              fromSeconds={2.2}
              durationSeconds={1.74}
              scale={40}
              color={index === leadIndex ? '#d2fd60' : '#b2c1bc'}
              strokeWidth={1.1}
            />
          </button>
        ))}
      </div>
    </section>
  )
}
