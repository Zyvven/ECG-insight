export type Page = 'sample' | 'results'
export type ThresholdMode = 'fixed' | 'example'
export type DataMode = 'real' | 'simulation'
export type ModelMode = 'browse' | 'inference'
export type ModelRun = 'smoke' | 'full'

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

export interface ModelInfo {
  mode: ModelMode
  model: 'cnn'
  run: ModelRun | null
  available: boolean
}

export interface RealPrediction {
  ecg_id: number
  model_id: 'cnn'
  run: ModelRun
  labels: string[]
  p: number[]
  thresholds: number[]
}
