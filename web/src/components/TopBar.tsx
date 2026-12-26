import type { DataMode, Page } from '../types'
import { Icon, type IconName } from './Icon'

const NAV_ITEMS: Array<{ page: Page; label: string; icon: IconName }> = [
  { page: 'sample', label: '样本分析', icon: 'wave' },
  { page: 'results', label: '实验结果', icon: 'chart' },
]

interface TopBarProps {
  page: Page
  onNavigate: (page: Page) => void
  dataMode: DataMode
  onDataModeChange: (mode: DataMode) => void
}

export function TopBar({
  page,
  onNavigate,
  dataMode,
  onDataModeChange,
}: TopBarProps) {
  const resultsDisabled = dataMode === 'real'

  return (
    <header>
      <div>
        <div className="brand row">
          <span className="logo row" aria-hidden="true">
            <i />
            <i />
            <i />
            <i />
            <i />
          </span>
          ECG Insight
        </div>
        <nav aria-label="页面">
          {NAV_ITEMS.map((item) => {
            const disabled = resultsDisabled && item.page === 'results'
            return (
              <button
                key={item.page}
                type="button"
                aria-pressed={page === item.page}
                disabled={disabled}
                title={
                  disabled
                    ? '整组实验结果与可调门槛待接入，可切换到模拟演示查看'
                    : undefined
                }
                onClick={() => onNavigate(item.page)}
              >
                <Icon name={item.icon} />
                {item.label}
                {disabled ? <span className="navHint">未接入</span> : null}
              </button>
            )
          })}
        </nav>
        <div className="row badge">
          <div className="sourceSwitch" role="group" aria-label="数据来源">
            <button
              type="button"
              aria-pressed={dataMode === 'real'}
              onClick={() => onDataModeChange('real')}
            >
              真实记录
            </button>
            <button
              type="button"
              aria-pressed={dataMode === 'simulation'}
              onClick={() => onDataModeChange('simulation')}
            >
              模拟演示
            </button>
          </div>
          <i />
          <span>教学演示用</span>
        </div>
      </div>
    </header>
  )
}
