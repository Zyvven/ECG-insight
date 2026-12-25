import type { RealSample } from '../types'
import { Icon } from './Icon'

interface RealSidebarProps {
  ids: number[]
  selectedId: number | null
  sample: RealSample | null
  sampleStatus: 'idle' | 'loading' | 'ready' | 'error'
  onSelect: (id: number) => void
}

export function RealSidebar({
  ids,
  selectedId,
  sample,
  sampleStatus,
  onSelect,
}: RealSidebarProps) {
  const selectedIndex = selectedId === null ? -1 : ids.indexOf(selectedId)
  const previousId =
    selectedIndex > 0 ? ids[selectedIndex - 1] : ids[ids.length - 1]
  const nextId =
    selectedIndex >= 0 ? ids[(selectedIndex + 1) % ids.length] : ids[0]
  const referenceLabels = sample
    ? sample.labels.filter((_, index) => sample.y[index] === 1)
    : []
  const indexText =
    selectedIndex >= 0 ? String(selectedIndex + 1).padStart(2, '0') : '--'
  const countText = String(ids.length).padStart(2, '0')

  return (
    <aside>
      <div className="row between">
        <div>
          <div className="eyebrow">
            真实记录　/　{indexText} OF {countText}
          </div>
          <div className="picker">
            <select
              aria-label="选择真实记录"
              value={selectedId ?? ''}
              onChange={(event) => onSelect(Number(event.target.value))}
              disabled={selectedId === null}
            >
              {selectedId === null ? (
                <option value="" disabled>
                  选择记录
                </option>
              ) : null}
              {ids.map((id) => (
                <option key={id} value={id}>
                  #{id}
                </option>
              ))}
            </select>
            <Icon name="down" />
          </div>
        </div>
        <div className="row">
          <button
            className="round"
            type="button"
            aria-label="上一条真实记录"
            onClick={() => onSelect(previousId)}
            disabled={selectedId === null || ids.length === 0}
          >
            <Icon name="left" />
          </button>
          <button
            className="round"
            type="button"
            aria-label="下一条真实记录"
            onClick={() => onSelect(nextId)}
            disabled={selectedId === null || ids.length === 0}
          >
            <Icon name="right" />
          </button>
        </div>
      </div>

      <div className="row answers" aria-live="polite">
        参考答案
        {sampleStatus === 'ready' && sample ? (
          referenceLabels.length > 0 ? (
            referenceLabels.map((label) => <b key={label}>{label}</b>)
          ) : (
            <span className="realMuted">无</span>
          )
        ) : sampleStatus === 'error' ? (
          <span className="realMuted">读取失败</span>
        ) : (
          <span className="realMuted">读取中…</span>
        )}
      </div>

      <div className="realNotice" role="status">
        <strong>模型尚未接入</strong>
        <p>
          当前只展示真实波形与参考标注，预测分数、判定、门槛和整组实验结果暂不可用。
        </p>
      </div>
    </aside>
  )
}
