import { useCallback, useEffect, useRef, useState } from 'react'
import { fetchResultsMetrics, isAbortError } from '../lib/api'
import type { MetricsSplit, ResultsMetricsBundle } from '../types'

type ResultsMetricsStatus = 'loading' | 'ready' | 'error'

export interface ResultsMetricsController {
  status: ResultsMetricsStatus
  data: ResultsMetricsBundle | null
  error: string | null
  retry: () => void
}

interface ResultsMetricsState {
  split: MetricsSplit
  status: ResultsMetricsStatus
  data: ResultsMetricsBundle | null
  error: string | null
}

export function useResultsMetrics(
  split: MetricsSplit,
): ResultsMetricsController {
  const [state, setState] = useState<ResultsMetricsState>({
    split,
    status: 'loading',
    data: null,
    error: null,
  })
  const [attempt, setAttempt] = useState(0)
  const requestRef = useRef(0)

  useEffect(() => {
    const controller = new AbortController()
    const requestId = ++requestRef.current
    setState({ split, status: 'loading', data: null, error: null })

    fetchResultsMetrics(split, controller.signal)
      .then((data) => {
        if (requestRef.current !== requestId) return
        setState({ split, status: 'ready', data, error: null })
      })
      .catch((error: unknown) => {
        if (isAbortError(error) || requestRef.current !== requestId) return
        setState({
          split,
          status: 'error',
          data: null,
          error:
            error instanceof Error
              ? error.message
              : split === 'test'
                ? '读取正式测试结果失败。'
                : '读取验证集汇总失败。',
        })
      })

    return () => controller.abort()
  }, [attempt, split])

  const retry = useCallback(() => {
    setState({ split, status: 'loading', data: null, error: null })
    setAttempt((value) => value + 1)
  }, [split])

  const visible =
    state.split === split
      ? state
      : { status: 'loading' as const, data: null, error: null }

  return {
    status: visible.status,
    data: visible.data,
    error: visible.error,
    retry,
  }
}
