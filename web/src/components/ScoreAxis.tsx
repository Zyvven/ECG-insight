import { getJudgmentChange, isImprovement, isRegression } from '../lib/evaluation'
import { formatScore } from '../lib/format'
import type { DemoRecord } from '../types'

interface ScoreAxisProps {
  records: DemoRecord[]
  labelIndex: number
  fixedThresholds: number[]
  exampleThresholds: number[]
}

interface ThresholdMarker {
  x: number
  label: string
  color: string
  anchor: 'start' | 'end'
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
  const sameThreshold = Math.abs(exampleThreshold - fixedThreshold) < 0.000001
  const leftX = Math.min(exampleX, fixedX)
  const rightX = Math.max(exampleX, fixedX)
  const exampleIsLeft = exampleX < fixedX

  const markers: ThresholdMarker[] = sameThreshold
    ? [
        {
          x: exampleX,
          label: `两门槛均为 ${exampleThreshold.toFixed(2)}（无变化）`,
          color: '#afb7b3',
          anchor: exampleX > 272.5 ? 'end' : 'start',
        },
      ]
    : [
        {
          x: leftX,
          label: exampleIsLeft
            ? `示例 ${exampleThreshold.toFixed(2)}`
            : `固定 ${fixedThreshold.toFixed(2)}`,
          color: exampleIsLeft ? '#d2fd60' : '#afb7b3',
          anchor: 'end',
        },
        {
          x: rightX,
          label: exampleIsLeft
            ? `固定 ${fixedThreshold.toFixed(2)}`
            : `示例 ${exampleThreshold.toFixed(2)}`,
          color: exampleIsLeft ? '#afb7b3' : '#d2fd60',
          anchor: 'start',
        },
      ]

  return (
    <svg
      viewBox="0 0 545 218"
      role="img"
      aria-label={
        sameThreshold
          ? 'STTC 分数轴，两门槛相同，判断无变化'
          : 'STTC 分数轴，示例门槛与固定门槛之间的记录会改变判断'
      }
    >
      {!sameThreshold && (
        <rect
          x={leftX}
          y={31}
          width={rightX - leftX}
          height={155}
          fill="#d2fd60"
          opacity=".09"
        />
      )}
      {sameThreshold ? (
        <path
          d={`M${exampleX} 31V186`}
          stroke="#afb7b3"
          strokeDasharray="4 3"
        />
      ) : (
        <>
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
        </>
      )}
      {markers.map((marker) => (
        <text
          key={marker.label}
          x={marker.x + (marker.anchor === 'end' ? -5 : 5)}
          y={20}
          textAnchor={marker.anchor}
          style={{ fill: marker.color }}
        >
          {marker.label}
        </text>
      ))}

      {records.map((record, index) => {
        const y = 48 + 41 * index
        const change = getJudgmentChange(
          record,
          labelIndex,
          fixedThresholds,
          exampleThresholds,
        )
        const color = isImprovement(change)
          ? '#d2fd60'
          : isRegression(change)
            ? '#ffad87'
            : '#b6c1bb'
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
              {formatScore(record.p[labelIndex], [
                fixedThreshold,
                exampleThreshold,
              ])}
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
