import { useCallback, useEffect, useRef, useState } from 'react'
import { isAbortError, predictRealSample } from '../lib/api'
import type { RealPrediction } from '../types'

type PredictionStatus = 'idle' | 'loading' | 'ready' | 'error'

export interface RealPredictionController {
  status: PredictionStatus
  prediction: RealPrediction | null
  error: string | null
  analyze: () => void
  clear: () => void
}

interface PredictionState {
  status: PredictionStatus
  prediction: RealPrediction | null
  error: string | null
}

export function useRealPrediction(
  ecgId: number | null,
  enabled: boolean,
): RealPredictionController {
  const [state, setState] = useState<PredictionState>({
    status: 'idle',
    prediction: null,
    error: null,
  })
  const requestRef = useRef(0)
  const controllerRef = useRef<AbortController | null>(null)
  const inFlightRef = useRef(false)

  const cancel = useCallback(() => {
    requestRef.current += 1
    controllerRef.current?.abort()
    controllerRef.current = null
    inFlightRef.current = false
  }, [])

  const clear = useCallback(() => {
    cancel()
    setState({ status: 'idle', prediction: null, error: null })
  }, [cancel])

  useEffect(() => {
    cancel()
    setState({ status: 'idle', prediction: null, error: null })
    return cancel
  }, [ecgId, enabled, cancel])

  const analyze = useCallback(() => {
    if (ecgId === null || !enabled || inFlightRef.current) return
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    const requestId = ++requestRef.current
    inFlightRef.current = true
    setState({ status: 'loading', prediction: null, error: null })

    predictRealSample(ecgId, controller.signal)
      .then((prediction) => {
        if (requestRef.current !== requestId) return
        inFlightRef.current = false
        controllerRef.current = null
        setState({ status: 'ready', prediction, error: null })
      })
      .catch((error: unknown) => {
        if (isAbortError(error) || requestRef.current !== requestId) return
        inFlightRef.current = false
        controllerRef.current = null
        setState({
          status: 'error',
          prediction: null,
          error: error instanceof Error ? error.message : '模型分析失败。',
        })
      })
  }, [ecgId, enabled])

  return {
    status: state.status,
    prediction: state.prediction,
    error: state.error,
    analyze,
    clear,
  }
}
