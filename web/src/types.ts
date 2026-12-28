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

export type ValidationLabel = 'NORM' | 'MI' | 'STTC' | 'CD' | 'HYP'
export type ValidationModel = 'cnn' | 'cnn_weighted'
export type ValidationRule = 'fixed' | 'tuned'
export type ValidationExperimentId = 'A1' | 'A2' | 'B1' | 'B2'

export interface ValidationScores {
  auroc: number
  auprc: number
  precision: number
  recall: number
  f1: number
}

export interface ValidationCounts {
  tp: number
  fp: number
  tn: number
  fn: number
}

export interface ValidationLabelMetric
  extends ValidationScores,
    ValidationCounts {}

export interface ValidationMacroMetric extends ValidationScores {
  valid_ranking_labels?: number
}

export interface ValidationMicroMetric
  extends ValidationScores,
    ValidationCounts {}

export type ValidationGroup = Record<ValidationLabel, ValidationLabelMetric> & {
  macro: ValidationMacroMetric
  micro: ValidationMicroMetric
}

export interface ValidationMetricsFile {
  val: Record<ValidationModel, Record<ValidationRule, ValidationGroup>>
}

export interface ValidationThresholdsFile {
  split: 'val'
  labels: ValidationLabel[]
  thresholds: Record<ValidationModel, number[]>
}

export interface ValidationManifestFile {
  split: 'val'
  sample_count: number
  labels: ValidationLabel[]
  sha256: Record<string, string>
}

export interface ValidationMetricsBundle {
  metrics: ValidationMetricsFile
  thresholds: ValidationThresholdsFile
  manifest: ValidationManifestFile
}

export type MetricsSplit = 'val' | 'test'

export interface TestMetricsFile {
  test: Record<ValidationModel, Record<ValidationRule, ValidationGroup>>
}

export interface TestManifestFile {
  split: 'test'
  sample_count: number
  labels: ValidationLabel[]
  freeze_sha256: string
  sha256: Record<string, string>
  inference_sha256: string
}

export interface TestMetricsBundle {
  metrics: TestMetricsFile
  thresholds: ValidationThresholdsFile
  manifest: TestManifestFile
}

export type ResultsMetricsFile = ValidationMetricsFile | TestMetricsFile
export type ResultsMetricsBundle = ValidationMetricsBundle | TestMetricsBundle
