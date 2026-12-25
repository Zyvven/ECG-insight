import { useCallback, useEffect, useRef, useState } from 'react'
import {
  fetchRealSample,
  fetchRealSampleIds,
  isAbortError,
} from '../lib/api'
import type { RealSample } from '../types'

type IdsStatus = 'loading' | 'ready' | 'error'
type SampleStatus = 'idle' | 'loading' | 'ready' | 'error'

export interface RealSamplesController {
  idsStatus: IdsStatus
  ids: number[]
  idsError: string | null
  selectedId: number | null
  sampleStatus: SampleStatus
  sample: RealSample | null
  sampleError: string | null
  selectId: (id: number) => void
  retryIds: () => void
  retrySample: () => void
}

interface IdsState {
  status: IdsStatus
  ids: number[]
  error: string | null
}

interface SampleState {
  status: SampleStatus
  sample: RealSample | null
  error: string | null
}

export function useRealSamples(): RealSamplesController {
  const [idsState, setIdsState] = useState<IdsState>({
    status: 'loading',
    ids: [],
    error: null,
  })
  const [selectedId, setSelectedId] = useState<number | null>(null)
  const [sampleState, setSampleState] = useState<SampleState>({
    status: 'idle',
    sample: null,
    error: null,
  })
  const [idsAttempt, setIdsAttempt] = useState(0)
  const [sampleAttempt, setSampleAttempt] = useState(0)
  const idsRequestRef = useRef(0)
  const sampleRequestRef = useRef(0)

  useEffect(() => {
    const controller = new AbortController()
    const requestId = ++idsRequestRef.current
    setIdsState({ status: 'loading', ids: [], error: null })
    setSelectedId(null)
    setSampleState({ status: 'idle', sample: null, error: null })

    fetchRealSampleIds(controller.signal)
      .then((ids) => {
        if (idsRequestRef.current !== requestId) return
        setIdsState({ status: 'ready', ids, error: null })
        setSelectedId((previous) =>
          previous !== null && ids.includes(previous) ? previous : ids[0],
        )
      })
      .catch((error: unknown) => {
        if (isAbortError(error) || idsRequestRef.current !== requestId) return
        setIdsState({
          status: 'error',
          ids: [],
          error: error instanceof Error ? error.message : '读取真实样本列表失败。',
        })
      })

    return () => controller.abort()
  }, [idsAttempt])

  useEffect(() => {
    if (selectedId === null) {
      setSampleState({ status: 'idle', sample: null, error: null })
      return
    }

    const controller = new AbortController()
    const requestId = ++sampleRequestRef.current
    setSampleState({ status: 'loading', sample: null, error: null })

    fetchRealSample(selectedId, controller.signal)
      .then((sample) => {
        if (sampleRequestRef.current !== requestId) return
        setSampleState({ status: 'ready', sample, error: null })
      })
      .catch((error: unknown) => {
        if (isAbortError(error) || sampleRequestRef.current !== requestId) return
        setSampleState({
          status: 'error',
          sample: null,
          error: error instanceof Error ? error.message : '读取真实样本失败。',
        })
      })

    return () => controller.abort()
  }, [selectedId, sampleAttempt])

  const selectId = useCallback(
    (id: number) => {
      if (!idsState.ids.includes(id) || selectedId === id) return
      // Clear the previous waveform in the same batch as the new selection so
      // the loading state can never show results from the old record.
      setSampleState({ status: 'loading', sample: null, error: null })
      setSelectedId(id)
    },
    [idsState.ids, selectedId],
  )

  const retryIds = useCallback(() => setIdsAttempt((value) => value + 1), [])
  const retrySample = useCallback(() => setSampleAttempt((value) => value + 1), [])

  return {
    idsStatus: idsState.status,
    ids: idsState.ids,
    idsError: idsState.error,
    selectedId,
    sampleStatus: sampleState.status,
    sample: sampleState.sample,
    sampleError: sampleState.error,
    selectId,
    retryIds,
    retrySample,
  }
}
