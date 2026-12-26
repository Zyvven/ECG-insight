import { useCallback, useEffect, useRef, useState } from 'react'
import { fetchValidationMetrics, isAbortError } from '../lib/api'
import type { ValidationMetricsBundle } from '../types'

type ValidationMetricsStatus = 'loading' | 'ready' | 'error'

export interface ValidationMetricsController {
  status: ValidationMetricsStatus
  data: ValidationMetricsBundle | null
  error: string | null
  retry: () => void
}

interface ValidationMetricsState {
  status: ValidationMetricsStatus
  data: ValidationMetricsBundle | null
  error: string | null
}

export function useValidationMetrics(): ValidationMetricsController {
  const [state, setState] = useState<ValidationMetricsState>({
    status: 'loading',
    data: null,
    error: null,
  })
  const [attempt, setAttempt] = useState(0)
  const requestRef = useRef(0)

  useEffect(() => {
    const controller = new AbortController()
    const requestId = ++requestRef.current
    setState({ status: 'loading', data: null, error: null })

    fetchValidationMetrics(controller.signal)
      .then((data) => {
        if (requestRef.current !== requestId) return
        setState({ status: 'ready', data, error: null })
      })
      .catch((error: unknown) => {
        if (isAbortError(error) || requestRef.current !== requestId) return
        setState({
          status: 'error',
          data: null,
          error:
            error instanceof Error
              ? error.message
              : '读取验证集汇总失败。',
        })
      })

    return () => controller.abort()
  }, [attempt])

  const retry = useCallback(() => setAttempt((value) => value + 1), [])

  return {
    status: state.status,
    data: state.data,
    error: state.error,
    retry,
  }
}
