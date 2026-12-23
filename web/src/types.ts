export type Page = 'sample' | 'results'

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
