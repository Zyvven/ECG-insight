import { useState } from 'react'
import { Icon } from '../components/Icon'
import { StatusPanel } from '../components/StatusPanel'
import { ValidationComparison } from '../components/ValidationComparison'
import { ValidationExperimentTable } from '../components/ValidationExperimentTable'
import { useValidationMetrics } from '../hooks/useValidationMetrics'
import {
  VALIDATION_SAMPLE_COUNT,
  formatCount,
  type ValidationComparisonId,
} from '../lib/validationMetrics'
import type { ValidationLabel } from '../types'

interface RealResultsPageProps {
  onBack: () => void
}

export function RealResultsPage({ onBack }: RealResultsPageProps) {
  const metrics = useValidationMetrics()
  const [label, setLabel] = useState<ValidationLabel>('HYP')
  const [comparisonId, setComparisonId] =
    useState<ValidationComparisonId>('cnn-threshold')
  const sampleCount = formatCount(VALIDATION_SAMPLE_COUNT)

  return (
    <>
      <div className="resultTop row between">
        <div>
          <div className="validationTitleRow">
            <h1>实验结果</h1>
            <span className="validationBadge">
              验证集 · {sampleCount} 条
            </span>
          </div>
          <p>
            类别门槛也在这 {sampleCount}{' '}
            条验证记录上选择；这张成绩单是同批数据的复核，不是最终测试成绩。
          </p>
        </div>
        <button type="button" onClick={onBack}>
          <Icon name="back" />
          返回样本分析
        </button>
      </div>

      {metrics.status === 'loading' ? (
        <StatusPanel
          title="正在读取验证结果…"
          message="从本机读取验证集四组汇总。"
        />
      ) : metrics.status === 'error' || metrics.data === null ? (
        <StatusPanel
          title="验证结果尚未就绪"
          message={
            metrics.error === '验证结果尚未就绪'
              ? '本地验证集汇总暂不可用。'
              : metrics.error ?? '读取验证集汇总失败。'
          }
          hint="请等待验证集汇总文件就绪后重试；页面不会显示模拟成绩。"
          actionLabel="重试"
          onAction={metrics.retry}
        />
      ) : (
        <>
          <ValidationComparison
            metrics={metrics.data.metrics}
            thresholds={metrics.data.thresholds}
            label={label}
            onLabelChange={setLabel}
            comparisonId={comparisonId}
            onComparisonChange={setComparisonId}
          />
          <ValidationExperimentTable
            metrics={metrics.data.metrics}
            thresholds={metrics.data.thresholds}
            label={label}
            comparisonId={comparisonId}
          />
        </>
      )}
    </>
  )
}
