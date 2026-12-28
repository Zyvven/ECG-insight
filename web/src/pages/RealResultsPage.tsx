import { useState } from 'react'
import { Icon } from '../components/Icon'
import { StatusPanel } from '../components/StatusPanel'
import { ValidationComparison } from '../components/ValidationComparison'
import { ValidationExperimentTable } from '../components/ValidationExperimentTable'
import { useResultsMetrics } from '../hooks/useResultsMetrics'
import {
  VALIDATION_SAMPLE_COUNT,
  formatCount,
  sampleCountForSplit,
  type ValidationComparisonId,
} from '../lib/validationMetrics'
import type { MetricsSplit, ValidationLabel } from '../types'

interface RealResultsPageProps {
  onBack: () => void
}

const VALIDATION_MISSING = '验证结果尚未就绪'
const TEST_MISSING = '正式测试结果尚未就绪'
const TEST_INVALID = '正式测试结果校验失败'

const SPLIT_OPTIONS: readonly { value: MetricsSplit; label: string }[] = [
  { value: 'val', label: '验证集' },
  { value: 'test', label: '正式测试集' },
]

export function RealResultsPage({ onBack }: RealResultsPageProps) {
  const [split, setSplit] = useState<MetricsSplit>('val')
  const metrics = useResultsMetrics(split)
  const [label, setLabel] = useState<ValidationLabel>('HYP')
  const [comparisonId, setComparisonId] =
    useState<ValidationComparisonId>('cnn-threshold')
  const sampleCount = sampleCountForSplit(split)
  const splitName = split === 'test' ? '正式测试集' : '验证集'
  const validationCount = formatCount(VALIDATION_SAMPLE_COUNT)

  const errorTitle =
    split === 'test'
      ? metrics.error === TEST_INVALID
        ? TEST_INVALID
        : '正式测试结果待导入'
      : '验证结果尚未就绪'
  const errorMessage =
    split === 'test'
      ? metrics.error === TEST_MISSING
        ? '本地正式测试汇总尚未导入；验证集结果仍可查看。'
        : metrics.error === TEST_INVALID
          ? '本地正式测试汇总与冻结清单不一致。'
          : metrics.error ?? '读取正式测试结果失败。'
      : metrics.error === VALIDATION_MISSING
        ? '本地验证集汇总暂不可用。'
        : metrics.error ?? '读取验证集汇总失败。'
  const errorHint =
    split === 'test'
      ? '请等待正式测试汇总包就绪后重试；页面不会回退到验证集或模拟成绩。'
      : '请等待验证集汇总文件就绪后重试；页面不会显示模拟成绩。'

  return (
    <>
      <div className="resultTop row between">
        <div>
          <div className="validationTitleRow">
            <h1>实验结果</h1>
            <span className="validationBadge">
              {splitName} · {formatCount(sampleCount)} 条
            </span>
            <div
              className="resultSplitSwitch"
              role="group"
              aria-label="实验数据集合"
            >
              {SPLIT_OPTIONS.map((option) => (
                <button
                  key={option.value}
                  type="button"
                  aria-pressed={split === option.value}
                  onClick={() => setSplit(option.value)}
                >
                  {option.label}
                </button>
              ))}
            </div>
          </div>
          <p>
            {split === 'test'
              ? `类别门槛来自验证集（${validationCount} 条），已冻结；这里只读展示独立测试集 ${formatCount(sampleCount)} 条记录的四组汇总，未在测试集上重新选择门槛。`
              : `类别门槛也在这 ${formatCount(sampleCount)} 条验证记录上选择；这张成绩单是同批数据的复核，不是最终测试成绩。`}
          </p>
        </div>
        <button type="button" onClick={onBack}>
          <Icon name="back" />
          返回样本分析
        </button>
      </div>

      {metrics.status === 'loading' ? (
        <StatusPanel
          title={
            split === 'test'
              ? '正在读取正式测试结果…'
              : '正在读取验证结果…'
          }
          message={
            split === 'test'
              ? '从本机读取正式测试集四组汇总，门槛沿用验证集冻结值。'
              : '从本机读取验证集四组汇总。'
          }
        />
      ) : metrics.status === 'error' || metrics.data === null ? (
        <StatusPanel
          title={errorTitle}
          message={errorMessage}
          hint={errorHint}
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
            split={split}
          />
          <ValidationExperimentTable
            metrics={metrics.data.metrics}
            thresholds={metrics.data.thresholds}
            label={label}
            comparisonId={comparisonId}
            split={split}
            sampleCount={sampleCount}
          />
        </>
      )}
    </>
  )
}
