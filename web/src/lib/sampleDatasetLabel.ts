import type { ModelMode } from '../types'

export function sampleDatasetLabel(
  mode: ModelMode | null | undefined,
): string {
  if (mode === 'inference') return '验证集'
  if (mode === 'browse') return '训练记录'
  return '真实记录'
}
