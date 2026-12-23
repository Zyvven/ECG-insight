import { getVerdict } from '../lib/evaluation'
import type { DemoRecord } from '../types'

interface ScoreAxisProps {
  records: DemoRecord[]
  labelIndex: number
  fixedThresholds: number[]
  exampleThresholds: number[]
}

export function ScoreAxis({
  records,
  labelIndex,
  fixedThresholds,
  exampleThresholds,
}: ScoreAxisProps) {
  const exampleThreshold = exampleThresholds[labelIndex]
  const fixedThreshold = fixedThresholds[labelIndex]
  const position = (score: number) => 116 + score * 367
  const exampleX = position(exampleThreshold)
  const fixedX = position(fixedThreshold)

  return (
    <svg
      viewBox="0 0 545 218"
      role="img"
      aria-label="STTC 分数轴，示例门槛与固定门槛之间的记录会改变判断"
    >
      <rect
        x={exampleX}
        y={31}
        width={fixedX - exampleX}
        height={155}
        fill="#d2fd60"
        opacity=".09"
      />
      <path
        d={`M${exampleX} 31V186`}
        stroke="#d2fd60"
        strokeDasharray="4 3"
      />
      <path
        d={`M${fixedX} 31V186`}
        stroke="#afb7b3"
        strokeDasharray="4 3"
      />
      <text x={exampleX - 5} y={20} textAnchor="end" style={{ fill: '#d2fd60' }}>
        示例 {exampleThreshold.toFixed(2)}
      </text>
      <text x={fixedX + 5} y={20}>
        固定 {fixedThreshold.toFixed(2)}
      </text>

      {records.map((record, index) => {
        const y = 48 + 41 * index
        const before = getVerdict(record, labelIndex, fixedThresholds)
        const after = getVerdict(record, labelIndex, exampleThresholds)
        const color =
          before === after ? '#b6c1bb' : after === '命中' ? '#d2fd60' : '#ffad87'
        const scoreX = position(record.p[labelIndex])
        return (
          <g key={record.ecg_id}>
            <text x={0} y={y + 5}>
              {record.ecg_id}
            </text>
            <path d={`M116 ${y}H483`} stroke="#47524d" strokeWidth={1.5} />
            <path
              d={`M116 ${y}H${scoreX}`}
              stroke={color}
              strokeWidth={2.5}
            />
            <circle
              cx={scoreX}
              cy={y}
              r={5}
              fill={color}
              stroke="#191e1d"
              strokeWidth={1.5}
            />
            <text
              x={544}
              y={y + 5}
              textAnchor="end"
              style={{ fill: color }}
            >
              {record.p[labelIndex].toFixed(2)}
            </text>
          </g>
        )
      })}

      <text className="fhead" x={116} y={210} textAnchor="middle">
        0
      </text>
      <text className="fhead" x={483} y={210} textAnchor="middle">
        1
      </text>
    </svg>
  )
}
