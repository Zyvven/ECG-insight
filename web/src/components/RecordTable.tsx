import { STTC_LABEL_INDEX } from '../data'
import { getJudgmentChange, getVerdict } from '../lib/evaluation'
import type { DemoRecord } from '../types'
import { Icon } from './Icon'

interface RecordTableProps {
  records: DemoRecord[]
  fixedThresholds: number[]
  exampleThresholds: number[]
}

export function RecordTable({
  records,
  fixedThresholds,
  exampleThresholds,
}: RecordTableProps) {
  const headers = [
    '样本编号',
    '参考答案',
    'STTC 分数',
    `固定 ${fixedThresholds[STTC_LABEL_INDEX].toFixed(2)}`,
    `示例 ${exampleThresholds[STTC_LABEL_INDEX].toFixed(2)}`,
    '判断变化',
    '',
  ]

  return (
    <div className="recordTable">
      <table>
        <thead>
          <tr>
            {headers.map((header) => (
              <th key={header}>{header}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {records.map((record) => {
            const fixed = getVerdict(record, STTC_LABEL_INDEX, fixedThresholds)
            const example = getVerdict(
              record,
              STTC_LABEL_INDEX,
              exampleThresholds,
            )
            const change = getJudgmentChange(
              record,
              STTC_LABEL_INDEX,
              fixedThresholds,
              exampleThresholds,
            )
            const changeClass =
              change === '—' ? '' : record.y[STTC_LABEL_INDEX] ? 'goodText' : 'badText'
            return (
              <tr key={record.ecg_id} title="第二轮开放：点选编号回看对应样本">
                <td>
                  <button type="button" disabled>
                    {record.ecg_id}
                  </button>
                </td>
                <td>{record.y[STTC_LABEL_INDEX] ? '有' : '无'}</td>
                <td>{record.p[STTC_LABEL_INDEX].toFixed(2)}</td>
                <td>{fixed}</td>
                <td>{example}</td>
                <td className={changeClass}>{change}</td>
                <td>
                  <Icon name="diag" />
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
