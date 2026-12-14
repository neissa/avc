from datetime import datetime, timezone
import uuid
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_id() -> str:
    return str(uuid.uuid4())


class PatientCase(Base):
    __tablename__ = "patient_cases"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    anonymous_code: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    clinical_label: Mapped[str] = mapped_column(String(200), default="Examen neuro-imagerie")
    modality: Mapped[str] = mapped_column(String(16), index=True)  # CT or MR
    mri_sequence: Mapped[str | None] = mapped_column(String(32), nullable=True)  # FLAIR, T2*, SWI, T1, DWI
    patient_age_years: Mapped[int | None] = mapped_column(Integer, nullable=True)
    patient_age_band: Mapped[str] = mapped_column(String(32), default="Inconnu")
    patient_sex: Mapped[str] = mapped_column(String(8), default="O")
    glasgow_coma_scale: Mapped[int] = mapped_column(Integer, default=13)

    study_description: Mapped[str] = mapped_column(String(255), default="")
    series_description: Mapped[str] = mapped_column(String(255), default="")
    manufacturer: Mapped[str] = mapped_column(String(128), default="")
    num_slices: Mapped[int] = mapped_column(Integer, default=0)
    rows: Mapped[int] = mapped_column(Integer, default=0)
    cols: Mapped[int] = mapped_column(Integer, default=0)
    pixel_spacing_y: Mapped[float] = mapped_column(Float, default=0.5)
    pixel_spacing_x: Mapped[float] = mapped_column(Float, default=0.5)
    slice_thickness_mm: Mapped[float] = mapped_column(Float, default=5.0)
    default_window_width: Mapped[float] = mapped_column(Float, default=80.0)
    default_window_level: Mapped[float] = mapped_column(Float, default=40.0)

    dicom_dir: Mapped[str] = mapped_column(String(512))
    volume_cache_path: Mapped[str] = mapped_column(String(512), default="")
    anonymization_report_json: Mapped[str] = mapped_column(Text, default="{}")
    status: Mapped[str] = mapped_column(String(32), default="ingested")
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    analyses: Mapped[list["AnalysisResult"]] = relationship(
        "AnalysisResult", back_populates="case", cascade="all, delete-orphan", order_by="desc(AnalysisResult.created_at)"
    )
    reports: Mapped[list["ClinicalReport"]] = relationship(
        "ClinicalReport", back_populates="case", cascade="all, delete-orphan", order_by="desc(ClinicalReport.created_at)"
    )


class AnalysisResult(Base):
    __tablename__ = "analysis_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    case_id: Mapped[str] = mapped_column(String(36), ForeignKey("patient_cases.id", ondelete="CASCADE"), index=True)

    engine_mode: Mapped[str] = mapped_column(String(64), default="radiological_hybrid")
    hemorrhage_detected: Mapped[bool] = mapped_column(Boolean, default=False)
    confidence_score: Mapped[float] = mapped_column(Float, default=0.0)
    primary_subtype: Mapped[str] = mapped_column(String(16), default="NONE")
    subtypes_json: Mapped[str] = mapped_column(Text, default="{}")

    volume_ml: Mapped[float] = mapped_column(Float, default=0.0)
    volume_abc2_ml: Mapped[float] = mapped_column(Float, default=0.0)
    max_diameters_mm_json: Mapped[str] = mapped_column(Text, default="{}")

    midline_shift_mm: Mapped[float] = mapped_column(Float, default=0.0)
    midline_shift_direction: Mapped[str] = mapped_column(String(32), default="none")
    midline_details_json: Mapped[str] = mapped_column(Text, default="{}")

    hemisphere: Mapped[str] = mapped_column(String(32), default="none")
    location_region: Mapped[str] = mapped_column(String(128), default="Aucune lésion détectée")
    infratentorial: Mapped[bool] = mapped_column(Boolean, default=False)
    ivh_present: Mapped[bool] = mapped_column(Boolean, default=False)

    mean_hu: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_hu: Mapped[float | None] = mapped_column(Float, nullable=True)
    signal_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)

    ich_score: Mapped[int] = mapped_column(Integer, default=0)
    ich_score_breakdown_json: Mapped[str] = mapped_column(Text, default="{}")
    estimated_30d_mortality_pct: Mapped[float] = mapped_column(Float, default=0.0)

    key_slice_index: Mapped[int] = mapped_column(Integer, default=0)
    slice_metrics_json: Mapped[str] = mapped_column(Text, default="[]")
    lesions_json: Mapped[str] = mapped_column(Text, default="[]")
    chronic_findings_json: Mapped[str] = mapped_column(Text, default="[]")
    fazekas_json: Mapped[str] = mapped_column(Text, default="{}")
    mask_path: Mapped[str] = mapped_column(String(512), default="")
    processing_time_ms: Mapped[int] = mapped_column(Integer, default=0)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    case: Mapped["PatientCase"] = relationship("PatientCase", back_populates="analyses")


class ClinicalReport(Base):
    __tablename__ = "clinical_reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    case_id: Mapped[str] = mapped_column(String(36), ForeignKey("patient_cases.id", ondelete="CASCADE"), index=True)
    analysis_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("analysis_results.id", ondelete="SET NULL"), nullable=True)

    provider_used: Mapped[str] = mapped_column(String(64), default="local_template")
    model_name: Mapped[str] = mapped_column(String(128), default="NeuroHemo-Clinical-Rules-v1")
    sections_json: Mapped[str] = mapped_column(Text, default="{}")
    full_markdown: Mapped[str] = mapped_column(Text, default="")
    clinician_notes: Mapped[str] = mapped_column(Text, default="")

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    case: Mapped["PatientCase"] = relationship("PatientCase", back_populates="reports")
