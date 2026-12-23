import raw from './fixtures/demo.json'
import type { DemoData } from './types'

export const demoData = raw as DemoData

export const LABEL_DESCRIPTIONS = [
  '正常',
  '心肌梗死',
  'ST-T 改变',
  '传导异常',
  '肥厚相关',
] as const

export const STTC_LABEL_INDEX = 2
export const DEFAULT_RECORD_INDEX = 0
