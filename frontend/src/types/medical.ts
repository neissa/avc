export interface AnonymizationSummary {
  tags_scrubbed: string[];
  files_processed: number;
  uid_remapped: boolean;
  hipaa_rgpd_compliant: boolean;
}

export interface SubtypePrediction {
  code: "IPH" | "IVH" | "SAH" | "SDH" | "EDH" | string;
  label_fr: string;
  probability: number;
  present: boolean;
  volume_ml: number;
  color_hex: string;
  peak_slice_index?: number | null;
  slice_start?: number | null;
  slice_end?: number | null;
}

export interface DetectedLesion {
  id: number;
  subtype: string;
  subtype_label_fr: string;
  color_hex: string;
  volume_ml: number;
  peak_slice_index: number;
  slice_start: number;
  slice_end: number;
  centroid_x: number;
  centroid_y: number;
  mean_hu: number | null;
  max_hu: number | null;
  signal_ratio: number | null;
  location_fr: string;
}

export interface MaxDiametersMM {
  a_mm: number;
  b_mm: number;
  c_mm: number;
}

export interface SliceMetric {
  slice_index: number;
  z_position_mm: number;
  hemorrhage_area_mm2: number;
  detected: boolean;
  primary_subtype: string;
  max_probability: number;
  mean_intensity: number | null;
  max_intensity: number | null;
}

export interface ChronicFinding {
  id: number;
  code: "CMB" | "CSS" | "CHRONIC_SCAR" | "WMH" | string;
  label_fr: string;
  category: "microbleed" | "siderosis" | "chronic_hematoma" | "leukopathy" | string;
  chronology: string;
  color_hex: string;
  diameter_mm: number;
  volume_ml: number;
  peak_slice_index: number;
  slice_start: number;
  slice_end: number;
  centroid_x: number;
  centroid_y: number;
  signal_ratio: number | null;
  location_fr: string;
  clinical_note: string;
}

export interface FazekasScoreOut {
  available: boolean;
  pvwmh_grade: number;
  dwmh_grade: number;
  global_grade: number;
  total_score: number;
  pvwmh_volume_ml: number;
  dwmh_volume_ml: number;
  total_wmh_volume_ml: number;
  dominant_compartment: string;
  interpretation_fr: string;
}

export interface MidlineSliceOverlay {
  ideal_x: number;
  shifted_x: number;
  y_top: number;
  y_bottom: number;
  shift_mm: number;
}

export interface ICHScoreBreakdown {
  gcs_points: number;
  volume_points: number;
  ivh_points: number;
  infratentorial_points: number;
  age_points: number;
  total_score: number;
  estimated_30d_mortality_pct: number;
}

export interface AnalysisOut {
  id: string;
  case_id: string;
  engine_mode: string;
  hemorrhage_detected: boolean;
  confidence_score: number;
  primary_subtype: string;
  subtypes: SubtypePrediction[];
  volume_ml: number;
  volume_abc2_ml: number;
  max_diameters_mm: MaxDiametersMM;
  midline_shift_mm: number;
  midline_shift_direction: "left_to_right" | "right_to_left" | "none" | string;
  midline_overlay: Record<string, MidlineSliceOverlay>;
  hemisphere: string;
  location_region: string;
  infratentorial: boolean;
  ivh_present: boolean;
  mean_hu: number | null;
  max_hu: number | null;
  signal_ratio: number | null;
  ich_score: number;
  ich_score_breakdown: ICHScoreBreakdown;
  estimated_30d_mortality_pct: number;
  key_slice_index: number;
  slice_metrics: SliceMetric[];
  lesions?: DetectedLesion[];
  chronic_findings?: ChronicFinding[];
  fazekas_score?: FazekasScoreOut | null;
  processing_time_ms: number;
  created_at: string;
}

export interface ReportSections {
  technique: string;
  resultats: string;
  quantification: string;
  conclusion: string;
  recommandations: string;
}

export interface ClinicalReportOut {
  id: string;
  case_id: string;
  analysis_id: string | null;
  provider_used: string;
  model_name: string;
  sections: ReportSections;
  full_markdown: string;
  clinician_notes: string;
  created_at: string;
  updated_at: string;
}

export interface PatientCaseSummary {
  id: string;
  anonymous_code: string;
  clinical_label: string;
  modality: "CT" | "MR" | string;
  mri_sequence: string | null;
  patient_age_years: number | null;
  patient_age_band: string;
  patient_sex: string;
  glasgow_coma_scale: number;
  num_slices: number;
  status: string;
  is_demo: boolean;
  created_at: string;
  hemorrhage_detected: boolean | null;
  primary_subtype: string | null;
  volume_ml: number | null;
  midline_shift_mm: number | null;
  ich_score: number | null;
}

export interface PatientCaseDetail extends PatientCaseSummary {
  study_description: string;
  series_description: string;
  manufacturer: string;
  rows: number;
  cols: number;
  pixel_spacing_y: number;
  pixel_spacing_x: number;
  slice_thickness_mm: number;
  default_window_width: number;
  default_window_level: number;
  anonymization_summary: AnonymizationSummary;
  latest_analysis: AnalysisOut | null;
  latest_report: ClinicalReportOut | null;
}

export interface SliceDataResponse {
  case_id: string;
  slice_index: number;
  num_slices: number;
  rows: number;
  cols: number;
  modality: "CT" | "MR" | string;
  mri_sequence: string | null;
  pixel_spacing_y: number;
  pixel_spacing_x: number;
  slice_thickness_mm: number;
  z_position_mm: number;
  min_value: number;
  max_value: number;
  default_window_width: number;
  default_window_level: number;
  unit: "HU" | "SI" | string;
  pixels_int16_b64: string;
  mask_uint8_b64: string | null;
  midline_overlay: MidlineSliceOverlay | null;
}

export interface SystemCapabilities {
  app_name: string;
  version: string;
  ai_engine_mode: string;
  pytorch_available: boolean;
  cuda_available: boolean;
  weights_loaded: boolean;
  llm_default_provider: string;
  configured_llm_providers: string[];
  disclaimer: string;
}
