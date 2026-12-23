import type { Page } from '../types'
import { Icon, type IconName } from './Icon'

const NAV_ITEMS: Array<{ page: Page; label: string; icon: IconName }> = [
  { page: 'sample', label: '样本分析', icon: 'wave' },
  { page: 'results', label: '实验结果', icon: 'chart' },
]

interface TopBarProps {
  page: Page
  onNavigate: (page: Page) => void
}

export function TopBar({ page, onNavigate }: TopBarProps) {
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
          {NAV_ITEMS.map((item) => (
            <button
              key={item.page}
              type="button"
              aria-pressed={page === item.page}
              onClick={() => onNavigate(item.page)}
            >
              <Icon name={item.icon} />
              {item.label}
            </button>
          ))}
        </nav>
        <div className="row badge">
          <b className="row">
            <Icon name="flask" />
            模拟数据
          </b>
          <i />
          <span>教学演示用</span>
        </div>
      </div>
    </header>
  )
}
