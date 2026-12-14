from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field


class AnonymizationSummary(BaseModel):
    tags_scrubbed: list[str] = Field(default_factory=list)
    files_processed: int = 0
    uid_remapped: bool = True
    hipaa_rgpd_compliant: bool = True


class SubtypePrediction(BaseModel):
    code: str  # IPH, IVH, SAH, SDH, EDH
    label_fr: str
    probability: float
    present: bool
    volume_ml: float = 0.0
    color_hex: str
    peak_slice_index: int | None = None
    slice_start: int | None = None
    slice_end: int | None = None


class DetectedLesion(BaseModel):
    id: int
    subtype: str
    subtype_label_fr: str
    color_hex: str
    volume_ml: float
    peak_slice_index: int
    slice_start: int
    slice_end: int
    centroid_x: float
    centroid_y: float
    mean_hu: float | None = None
    max_hu: float | None = None
    signal_ratio: float | None = None
    location_fr: str


class MaxDiametersMM(BaseModel):
    a_mm: float = 0.0
    b_mm: float = 0.0
    c_mm: float = 0.0


class SliceMetric(BaseModel):
    slice_index: int
    z_position_mm: float
    hemorrhage_area_mm2: float
    detected: bool
    primary_subtype: str
    max_probability: float
    mean_intensity: float | None = None
    max_intensity: float | None = None


class ChronicFinding(BaseModel):
    id: int
    code: str  # CMB, CSS, CHRONIC_SCAR, WMH
    label_fr: str
    category: str  # microbleed, siderosis, chronic_hematoma, leukopathy
    chronology: str = "Ancien / Chronique"
    color_hex: str
    diameter_mm: float
    volume_ml: float
    peak_slice_index: int
    slice_start: int
    slice_end: int
    centroid_x: float
    centroid_y: float
    signal_ratio: float | None = None
    location_fr: str
    clinical_note: str


class FazekasScoreOut(BaseModel):
    available: bool = False
    pvwmh_grade: int = 0
    dwmh_grade: int = 0
    global_grade: int = 0
    total_score: int = 0
    pvwmh_volume_ml: float = 0.0
    dwmh_volume_ml: float = 0.0
    total_wmh_volume_ml: float = 0.0
    dominant_compartment: str = "aucun"
    interpretation_fr: str = ""


class MidlineSliceOverlay(BaseModel):
    ideal_x: float
    shifted_x: float
    y_top: float
    y_bottom: float
    shift_mm: float


class ICHScoreBreakdown(BaseModel):
    gcs_points: int = 0
    volume_points: int = 0
    ivh_points: int = 0
    infratentorial_points: int = 0
    age_points: int = 0
    total_score: int = 0
    estimated_30d_mortality_pct: float = 0.0


class AnalysisOut(BaseModel):
    id: str
    case_id: str
    engine_mode: str
    hemorrhage_detected: bool
    confidence_score: float
    primary_subtype: str
    subtypes: list[SubtypePrediction]
    volume_ml: float
    volume_abc2_ml: float
    max_diameters_mm: MaxDiametersMM
    midline_shift_mm: float
    midline_shift_direction: str
    midline_overlay: dict[str, MidlineSliceOverlay] = Field(default_factory=dict)
    hemisphere: str
    location_region: str
    infratentorial: bool
    ivh_present: bool
    mean_hu: float | None = None
    max_hu: float | None = None
    signal_ratio: float | None = None
    ich_score: int
    ich_score_breakdown: ICHScoreBreakdown
    estimated_30d_mortality_pct: float
    key_slice_index: int
    slice_metrics: list[SliceMetric]
    lesions: list[DetectedLesion] = Field(default_factory=list)
    chronic_findings: list[ChronicFinding] = Field(default_factory=list)
    fazekas_score: FazekasScoreOut | None = None
    processing_time_ms: int
    created_at: datetime


class ReportSections(BaseModel):
    technique: str
    resultats: str
    quantification: str
    conclusion: str
    recommandations: str


class ClinicalReportOut(BaseModel):
    id: str
    case_id: str
    analysis_id: str | None = None
    provider_used: str
    model_name: str
    sections: ReportSections
    full_markdown: str
    clinician_notes: str
    created_at: datetime
    updated_at: datetime


class PatientCaseSummary(BaseModel):
    id: str
    anonymous_code: str
    clinical_label: str
    modality: str
    mri_sequence: str | None = None
    patient_age_years: int | None = None
    patient_age_band: str
    patient_sex: str
    glasgow_coma_scale: int
    num_slices: int
    status: str
    is_demo: bool
    created_at: datetime
    hemorrhage_detected: bool | None = None
    primary_subtype: str | None = None
    volume_ml: float | None = None
    midline_shift_mm: float | None = None
    ich_score: int | None = None


class PatientCaseDetail(PatientCaseSummary):
    study_description: str
    series_description: str
    manufacturer: str
    rows: int
    cols: int
    pixel_spacing_y: float
    pixel_spacing_x: float
    slice_thickness_mm: float
    default_window_width: float
    default_window_level: float
    anonymization_summary: AnonymizationSummary
    latest_analysis: AnalysisOut | None = None
    latest_report: ClinicalReportOut | None = None


class ClinicalParamsUpdate(BaseModel):
    clinical_label: str | None = None
    patient_age_years: int | None = Field(default=None, ge=0, le=120)
    patient_sex: str | None = Field(default=None, pattern="^[MFO]$")
    glasgow_coma_scale: int | None = Field(default=None, ge=3, le=15)


class ReportGenerateRequest(BaseModel):
    provider: str | None = None  # auto, gemini, openai, ollama, local_template
    clinician_notes: str | None = None


class ReportNotesUpdate(BaseModel):
    clinician_notes: str


class SliceDataResponse(BaseModel):
    case_id: str
    slice_index: int
    num_slices: int
    rows: int
    cols: int
    modality: str
    mri_sequence: str | None = None
    pixel_spacing_y: float
    pixel_spacing_x: float
    slice_thickness_mm: float
    z_position_mm: float
    min_value: float
    max_value: float
    default_window_width: float
    default_window_level: float
    unit: str  # "HU" for CT, "SI" for MR
    pixels_int16_b64: str
    mask_uint8_b64: str | None = None
    midline_overlay: MidlineSliceOverlay | None = None


class DemoSeedResponse(BaseModel):
    created_cases: list[PatientCaseSummary]
    message: str


class SystemCapabilities(BaseModel):
    app_name: str
    version: str
    ai_engine_mode: str
    pytorch_available: bool
    cuda_available: bool
    weights_loaded: bool
    llm_default_provider: str
    configured_llm_providers: list[str]
    disclaimer: str
