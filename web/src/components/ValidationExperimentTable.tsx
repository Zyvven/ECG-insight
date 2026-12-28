import { useState } from 'react'
import { LABEL_DESCRIPTIONS } from '../data'
import {
  VALIDATION_EXPERIMENTS,
  VALIDATION_LABELS,
  buildValidationComparison,
  formatCount,
  formatMetric,
  formatThreshold,
  getValidationGroup,
  microCountForSplit,
  thresholdForExperiment,
  validationLabelIndex,
  type ValidationComparisonId,
} from '../lib/validationMetrics'
import type {
  MetricsSplit,
  ResultsMetricsFile,
  ValidationExperimentId,
  ValidationLabel,
  ValidationThresholdsFile,
} from '../types'
import { Icon } from './Icon'

interface ValidationExperimentTableProps {
  metrics: ResultsMetricsFile
  thresholds: ValidationThresholdsFile
  label: ValidationLabel
  comparisonId: ValidationComparisonId
  split: MetricsSplit
  sampleCount: number
}

const COLUMN_COUNT = 10

export function ValidationExperimentTable({
  metrics,
  thresholds,
  label,
  comparisonId,
  split,
  sampleCount,
}: ValidationExperimentTableProps) {
  const [expanded, setExpanded] = useState<Set<ValidationExperimentId>>(
    () => new Set(),
  )
  const comparison = buildValidationComparison(
    metrics,
    thresholds,
    comparisonId,
    label,
    split,
  )
  const comparedIds = new Set([comparison.before.id, comparison.after.id])
  const splitName = split === 'test' ? '正式测试集' : '验证集'

  const toggle = (id: ValidationExperimentId) => {
    setExpanded((previous) => {
      const next = new Set(previous)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  return (
    <section
      className="validationTableSection"
      aria-labelledby="validation-table-title"
    >
      <div className="row between validationTableTitle">
        <div>
          <h2 id="validation-table-title">
            {split === 'test' ? '四组正式测试成绩' : '四组验证成绩'}
          </h2>
          <p>
            每行一个实验；当前类别 {label}，高亮为正在比较的两行。
          </p>
        </div>
        <span className="validationTableHint">
          展开行查看五类、macro 和 micro 的五项指标
        </span>
      </div>

      <div className="validationTableWrap">
        <table className="validationTable" aria-labelledby="validation-table-title">
          <thead>
            <tr>
              <th scope="col">实验</th>
              <th scope="col">训练方式</th>
              <th scope="col">门槛规则（{label}）</th>
              <th scope="col">Macro-F1</th>
              <th scope="col">Macro-AUROC</th>
              <th scope="col">Macro-AUPRC</th>
              <th scope="col">{label} 召回率</th>
              <th scope="col">{label} FN</th>
              <th scope="col">{label} FP</th>
              <th scope="col">五类指标</th>
            </tr>
          </thead>
          <tbody>
            {VALIDATION_EXPERIMENTS.map((experiment) => {
              const group = getValidationGroup(metrics, experiment, split)
              const selected = group[label]
              const threshold = thresholdForExperiment(
                thresholds,
                experiment,
                label,
              )
              const isCompared = comparedIds.has(experiment.id)
              const isExpanded = expanded.has(experiment.id)
              const detailId = `validation-details-${experiment.id}`
              return [
                <tr
                  key={experiment.id}
                  className={isCompared ? 'isCompared' : undefined}
                >
                  <td>
                    <span className="validationExperimentId">
                      {experiment.id}
                    </span>
                    {isCompared ? (
                      <span className="comparisonTag">对照</span>
                    ) : null}
                  </td>
                  <td>{experiment.trainingLabel}</td>
                  <td>
                    {experiment.ruleLabel}{' '}
                    {formatThreshold(threshold)}
                  </td>
                  <td>{formatMetric(group.macro.f1)}</td>
                  <td>{formatMetric(group.macro.auroc)}</td>
                  <td>{formatMetric(group.macro.auprc)}</td>
                  <td>{formatMetric(selected.recall)}</td>
                  <td>{formatCount(selected.fn)}</td>
                  <td>{formatCount(selected.fp)}</td>
                  <td>
                    <button
                      type="button"
                      className="validationDetailsButton"
                      aria-expanded={isExpanded}
                      aria-controls={detailId}
                      onClick={() => toggle(experiment.id)}
                    >
                      {isExpanded ? '收起' : '展开'}
                      <Icon name={isExpanded ? 'down' : 'right'} />
                    </button>
                  </td>
                </tr>,
                isExpanded ? (
                  <tr className="validationDetailRow" key={detailId}>
                    <td colSpan={COLUMN_COUNT} id={detailId}>
                      <div className="validationDetail">
                        <div className="validationDetailHead">
                          <strong>
                            {experiment.id} · {experiment.trainingLabel} ·{' '}
                            {experiment.ruleLabel}
                          </strong>
                          <span>
                            {splitName} {formatCount(sampleCount)} 条 ·{' '}
                            {formatCount(microCountForSplit(split))} 次判断
                          </span>
                        </div>
                        <div className="validationDetailScroll">
                          <table
                            className="validationDetailTable"
                            aria-label={`${experiment.id} 五类、macro 和 micro 指标`}
                          >
                            <thead>
                              <tr>
                                <th scope="col">组</th>
                                <th scope="col">AUROC</th>
                                <th scope="col">AUPRC</th>
                                <th scope="col">Precision</th>
                                <th scope="col">Recall</th>
                                <th scope="col">F1</th>
                                <th scope="col">TP</th>
                                <th scope="col">FP</th>
                                <th scope="col">TN</th>
                                <th scope="col">FN</th>
                              </tr>
                            </thead>
                            <tbody>
                              {VALIDATION_LABELS.map((item) => {
                                const leaf = group[item]
                                return (
                                  <tr key={item}>
                                    <td>
                                      <b>{item}</b>
                                      <small>
                                        {
                                          LABEL_DESCRIPTIONS[
                                            validationLabelIndex(item)
                                          ]
                                        }
                                      </small>
                                    </td>
                                    <td>{formatMetric(leaf.auroc)}</td>
                                    <td>{formatMetric(leaf.auprc)}</td>
                                    <td>{formatMetric(leaf.precision)}</td>
                                    <td>{formatMetric(leaf.recall)}</td>
                                    <td>{formatMetric(leaf.f1)}</td>
                                    <td>{formatCount(leaf.tp)}</td>
                                    <td>{formatCount(leaf.fp)}</td>
                                    <td>{formatCount(leaf.tn)}</td>
                                    <td>{formatCount(leaf.fn)}</td>
                                  </tr>
                                )
                              })}
                              <tr className="validationSummaryRow">
                                <td>
                                  <b>macro</b>
                                </td>
                                <td>{formatMetric(group.macro.auroc)}</td>
                                <td>{formatMetric(group.macro.auprc)}</td>
                                <td>{formatMetric(group.macro.precision)}</td>
                                <td>{formatMetric(group.macro.recall)}</td>
                                <td>{formatMetric(group.macro.f1)}</td>
                                <td>—</td>
                                <td>—</td>
                                <td>—</td>
                                <td>—</td>
                              </tr>
                              <tr className="validationSummaryRow">
                                <td>
                                  <b>micro</b>
                                </td>
                                <td>{formatMetric(group.micro.auroc)}</td>
                                <td>{formatMetric(group.micro.auprc)}</td>
                                <td>{formatMetric(group.micro.precision)}</td>
                                <td>{formatMetric(group.micro.recall)}</td>
                                <td>{formatMetric(group.micro.f1)}</td>
                                <td>{formatCount(group.micro.tp)}</td>
                                <td>{formatCount(group.micro.fp)}</td>
                                <td>{formatCount(group.micro.tn)}</td>
                                <td>{formatCount(group.micro.fn)}</td>
                              </tr>
                            </tbody>
                          </table>
                        </div>
                      </div>
                    </td>
                  </tr>
                ) : null,
              ]
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}
