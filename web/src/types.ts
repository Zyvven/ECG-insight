export type Page = 'sample' | 'results'
export type ThresholdMode = 'fixed' | 'example'
export type DataMode = 'real' | 'simulation'

export interface DemoRecord {
  ecg_id: string
  y: number[]
  p: number[]
}

export interface DemoData {
  synthetic: boolean
  labels: string[]
  thresholds: {
    fixed: number[]
    example: number[]
  }
  records: DemoRecord[]
}

export interface RealSample {
  source: 'ptbxl'
  ecg_id: number
  fs: number
  unit: string
  leads: string[]
  signal: number[][]
  labels: string[]
  y: number[]
}
