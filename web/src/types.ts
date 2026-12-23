export interface PhaseInfo {
  index: number
  name: string
  cn: string
  color: string
  total: number
  test: number
  biology: string
  group: 'interphase' | 'mitotic'
}

export interface CheckpointInfo {
  id: string
  exp: string
  file: string
  modality: 'full' | 'label_free'
  size_bytes: number
}

export interface FigureInfo {
  id: string
  title: string
  tag: string
}

export interface MetaPayload {
  device: string
  total_cells: number
  split: {
    train: number
    val: number
    test: number
  }
  phases: PhaseInfo[]
  checkpoints: CheckpointInfo[]
  summary: Record<string, any>
  summary_table: Record<string, any>[]
  figures: FigureInfo[]
}

export interface SampleItem {
  id: string
  phase_index: number
  name: string
  cn: string
  is_ood: boolean
  preview: string
}

export interface ProbItem {
  index: number
  name: string
  cn: string
  prob: number
  color: string
}

export interface InferResult {
  source_label: string
  ground_truth: string | null
  modality: 'full' | 'label_free'
  virtual_stain?: boolean
  ckpt: string
  pred_idx: number
  pred_name: string
  pred_cn: string
  max_conf: number
  entropy: number
  entropy_thresh: number
  warn_flag: boolean
  elapsed_ms: number
  mc_samples: number
  biology_card: string
  probs: ProbItem[]
  views: {
    composite: string
    gradcam: string
    ch3_bf: string
    ch6_df: string
    ch4_pi: string
  }
}

export interface BatchResult {
  total: number
  elapsed_ms: number
  throughput: number
  modality: 'full' | 'label_free'
  proliferation_index: number
  mitotic_index: number
  interphase_count: number
  mitotic_count: number
  distribution: {
    index: number
    name: string
    cn: string
    count: number
    pct: number
    color: string
  }[]
  records: {
    cell_id: string
    true_phase: string
    pred_phase: string
    confidence: number
    match: boolean | null
  }[]
  csv_url: string
}

export interface TrainState {
  status: string
  exp_name: string
  current_epoch: number
  total_epochs: number
  best_score: number
  best_val_loss: number | null
  device: string
  history: {
    train_loss: number[]
    val_loss: number[]
    val_acc: number[]
    val_bal_acc: number[]
    val_macro_f1: number[]
  }
  logs: string[]
  saved_checkpoints: {
    name: string
    path: string
    exists: boolean
    size_bytes: number
  }[]
  checkpoints: CheckpointInfo[]
}
