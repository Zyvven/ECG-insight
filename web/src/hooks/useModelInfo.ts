import { useCallback, useEffect, useRef, useState } from 'react'
import { fetchModelInfo, isAbortError } from '../lib/api'
import type { ModelInfo } from '../types'

type ModelStatus = 'loading' | 'ready' | 'error'

export interface ModelInfoController {
  status: ModelStatus
  info: ModelInfo | null
  error: string | null
  retry: () => void
}

interface ModelState {
  status: ModelStatus
  info: ModelInfo | null
  error: string | null
}

export function useModelInfo(): ModelInfoController {
  const [state, setState] = useState<ModelState>({
    status: 'loading',
    info: null,
    error: null,
  })
  const [attempt, setAttempt] = useState(0)
  const requestRef = useRef(0)

  useEffect(() => {
    const controller = new AbortController()
    const requestId = ++requestRef.current
    setState({ status: 'loading', info: null, error: null })

    fetchModelInfo(controller.signal)
      .then((info) => {
        if (requestRef.current !== requestId) return
        setState({ status: 'ready', info, error: null })
      })
      .catch((error: unknown) => {
        if (isAbortError(error) || requestRef.current !== requestId) return
        setState({
          status: 'error',
          info: null,
          error: error instanceof Error ? error.message : '读取模型状态失败。',
        })
      })

    return () => controller.abort()
  }, [attempt])

  const retry = useCallback(() => setAttempt((value) => value + 1), [])

  return {
    status: state.status,
    info: state.info,
    error: state.error,
    retry,
  }
}
