from __future__ import annotations

import json
from pathlib import Path
import shutil

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import AnalysisResult, ClinicalReport, PatientCase
from app.schemas import (
    AnalysisOut,
    AnonymizationSummary,
    ChronicFinding,
    ClinicalParamsUpdate,
    ClinicalReportOut,
    DemoSeedResponse,
    DetectedLesion,
    FazekasScoreOut,
    ICHScoreBreakdown,
    MaxDiametersMM,
    MidlineSliceOverlay,
    PatientCaseDetail,
    PatientCaseSummary,
    ReportSections,
    SliceMetric,
    SubtypePrediction,
)
from app.services.analysis_pipeline import compute_ich_score, run_hemorrhage_analysis
from app.services.dicom_service import age_to_band, ingest_dicom_files, load_cached_volume
from app.services.llm_report_service import generate_clinical_report
from app.services.sample_dicom_generator import generate_all_demo_series


router = APIRouter(prefix="/api/cases", tags=["Dossiers patients anonymisés"])


def serialize_analysis(a: AnalysisResult) -> AnalysisOut:
    subtypes_raw = json.loads(a.subtypes_json or "[]")
    dims_raw = json.loads(a.max_diameters_mm_json or "{}")
    midline_raw = json.loads(a.midline_details_json or "{}")
    ich_raw = json.loads(a.ich_score_breakdown_json or "{}")
    slice_raw = json.loads(a.slice_metrics_json or "[]")
    lesions_raw = json.loads(getattr(a, "lesions_json", None) or "[]")
    chronic_raw = json.loads(getattr(a, "chronic_findings_json", None) or "[]")
    fazekas_raw = json.loads(getattr(a, "fazekas_json", None) or "{}")
    fazekas_obj = FazekasScoreOut(**fazekas_raw) if fazekas_raw and fazekas_raw.get("available") else None

    return AnalysisOut(
        id=a.id,
        case_id=a.case_id,
        engine_mode=a.engine_mode,
        hemorrhage_detected=a.hemorrhage_detected,
        confidence_score=a.confidence_score,
        primary_subtype=a.primary_subtype,
        subtypes=[SubtypePrediction(**s) for s in subtypes_raw],
        volume_ml=a.volume_ml,
        volume_abc2_ml=a.volume_abc2_ml,
        max_diameters_mm=MaxDiametersMM(**dims_raw),
        midline_shift_mm=a.midline_shift_mm,
        midline_shift_direction=a.midline_shift_direction,
        midline_overlay={k: MidlineSliceOverlay(**v) for k, v in midline_raw.items()},
        hemisphere=a.hemisphere,
        location_region=a.location_region,
        infratentorial=a.infratentorial,
        ivh_present=a.ivh_present,
        mean_hu=a.mean_hu,
        max_hu=a.max_hu,
        signal_ratio=a.signal_ratio,
        ich_score=a.ich_score,
        ich_score_breakdown=ICHScoreBreakdown(**ich_raw),
        estimated_30d_mortality_pct=a.estimated_30d_mortality_pct,
        key_slice_index=a.key_slice_index,
        slice_metrics=[SliceMetric(**m) for m in slice_raw],
        lesions=[DetectedLesion(**l) for l in lesions_raw],
        chronic_findings=[ChronicFinding(**cf) for cf in chronic_raw],
        fazekas_score=fazekas_obj,
        processing_time_ms=a.processing_time_ms,
        created_at=a.created_at,
    )


def serialize_report(r: ClinicalReport) -> ClinicalReportOut:
    sections_raw = json.loads(r.sections_json or "{}")
    return ClinicalReportOut(
        id=r.id,
        case_id=r.case_id,
        analysis_id=r.analysis_id,
        provider_used=r.provider_used,
        model_name=r.model_name,
        sections=ReportSections(
            technique=sections_raw.get("technique", ""),
            resultats=sections_raw.get("resultats", ""),
            quantification=sections_raw.get("quantification", ""),
            conclusion=sections_raw.get("conclusion", ""),
            recommandations=sections_raw.get("recommandations", ""),
        ),
        full_markdown=r.full_markdown,
        clinician_notes=r.clinician_notes,
        created_at=r.created_at,
        updated_at=r.updated_at,
    )


def serialize_case_summary(case: PatientCase) -> PatientCaseSummary:
    latest = case.analyses[0] if case.analyses else None
    return PatientCaseSummary(
        id=case.id,
        anonymous_code=case.anonymous_code,
        clinical_label=case.clinical_label,
        modality=case.modality,
        mri_sequence=case.mri_sequence,
        patient_age_years=case.patient_age_years,
        patient_age_band=case.patient_age_band,
        patient_sex=case.patient_sex,
        glasgow_coma_scale=case.glasgow_coma_scale,
        num_slices=case.num_slices,
        status=case.status,
        is_demo=case.is_demo,
        created_at=case.created_at,
        hemorrhage_detected=latest.hemorrhage_detected if latest else None,
        primary_subtype=latest.primary_subtype if latest else None,
        volume_ml=latest.volume_ml if latest else None,
        midline_shift_mm=latest.midline_shift_mm if latest else None,
        ich_score=latest.ich_score if latest else None,
    )


def serialize_case_detail(case: PatientCase) -> PatientCaseDetail:
    summary = serialize_case_summary(case)
    anon_raw = json.loads(case.anonymization_report_json or "{}")
    latest_a = serialize_analysis(case.analyses[0]) if case.analyses else None
    latest_r = serialize_report(case.reports[0]) if case.reports else None
    return PatientCaseDetail(
        **summary.model_dump(),
        study_description=case.study_description,
        series_description=case.series_description,
        manufacturer=case.manufacturer,
        rows=case.rows,
        cols=case.cols,
        pixel_spacing_y=case.pixel_spacing_y,
        pixel_spacing_x=case.pixel_spacing_x,
        slice_thickness_mm=case.slice_thickness_mm,
        default_window_width=case.default_window_width,
        default_window_level=case.default_window_level,
        anonymization_summary=AnonymizationSummary(**anon_raw),
        latest_analysis=latest_a,
        latest_report=latest_r,
    )


async def persist_analysis_and_report(db: Session, case: PatientCase) -> tuple[AnalysisResult, ClinicalReport]:
    def _compute():
        volume, z_positions = load_cached_volume(case.volume_cache_path)
        return run_hemorrhage_analysis(
            case_id=case.id,
            volume=volume,
            z_positions=z_positions,
            modality=case.modality,
            mri_sequence=case.mri_sequence,
            pixel_spacing_y=case.pixel_spacing_y,
            pixel_spacing_x=case.pixel_spacing_x,
            slice_thickness_mm=case.slice_thickness_mm,
            glasgow_coma_scale=case.glasgow_coma_scale,
            patient_age_years=case.patient_age_years,
        )

    result = await run_in_threadpool(_compute)
    analysis_row = AnalysisResult(
        case_id=case.id,
        engine_mode=result["engine_mode"],
        hemorrhage_detected=result["hemorrhage_detected"],
        confidence_score=result["confidence_score"],
        primary_subtype=result["primary_subtype"],
        subtypes_json=json.dumps(result["subtypes"], ensure_ascii=False),
        volume_ml=result["volume_ml"],
        volume_abc2_ml=result["volume_abc2_ml"],
        max_diameters_mm_json=json.dumps(result["max_diameters_mm"]),
        midline_shift_mm=result["midline_shift_mm"],
        midline_shift_direction=result["midline_shift_direction"],
        midline_details_json=json.dumps(result["midline_overlay"]),
        hemisphere=result["hemisphere"],
        location_region=result["location_region"],
        infratentorial=result["infratentorial"],
        ivh_present=result["ivh_present"],
        mean_hu=result["mean_hu"],
        max_hu=result["max_hu"],
        signal_ratio=result["signal_ratio"],
        ich_score=result["ich_score"],
        ich_score_breakdown_json=json.dumps(result["ich_score_breakdown"]),
        estimated_30d_mortality_pct=result["estimated_30d_mortality_pct"],
        key_slice_index=result["key_slice_index"],
        slice_metrics_json=json.dumps(result["slice_metrics"]),
        lesions_json=json.dumps(result.get("lesions", []), ensure_ascii=False),
        chronic_findings_json=json.dumps(result.get("chronic_findings", []), ensure_ascii=False),
        fazekas_json=json.dumps(result.get("fazekas_score") or {}, ensure_ascii=False),
        mask_path=result["mask_path"],
        processing_time_ms=result["processing_time_ms"],
    )
    db.add(analysis_row)
    case.status = "analyzed"
    db.flush()

    case_info = {
        "anonymous_code": case.anonymous_code,
        "modality": case.modality,
        "mri_sequence": case.mri_sequence,
        "patient_age_band": case.patient_age_band,
        "patient_sex": case.patient_sex,
        "glasgow_coma_scale": case.glasgow_coma_scale,
        "num_slices": case.num_slices,
        "slice_thickness_mm": case.slice_thickness_mm,
        "series_description": case.series_description,
    }
    rep = await generate_clinical_report(case_info, result)
    report_row = ClinicalReport(
        case_id=case.id,
        analysis_id=analysis_row.id,
        provider_used=rep["provider_used"],
        model_name=rep["model_name"],
        sections_json=json.dumps(rep["sections"], ensure_ascii=False),
        full_markdown=rep["full_markdown"],
        clinician_notes="",
    )
    db.add(report_row)
    db.commit()
    db.refresh(case)
    db.refresh(analysis_row)
    db.refresh(report_row)
    return analysis_row, report_row


@router.get("", response_model=list[PatientCaseSummary])
def list_cases(db: Session = Depends(get_db)):
    cases = db.query(PatientCase).order_by(PatientCase.created_at.desc()).all()
    return [serialize_case_summary(c) for c in cases]


@router.post("/upload", response_model=PatientCaseDetail)
async def upload_dicom_case(
    files: list[UploadFile] = File(...),
    clinical_label: str = Form("Série DICOM importée"),
    patient_age_years: int | None = Form(None),
    patient_sex: str | None = Form(None),
    glasgow_coma_scale: int = Form(13),
    auto_analyze: bool = Form(True),
    db: Session = Depends(get_db),
):
    raw_files: list[tuple[str, bytes]] = []
    for f in files:
        content = await f.read()
        if content:
            raw_files.append((f.filename or "slice.dcm", content))

    try:
        ingested = await run_in_threadpool(
            ingest_dicom_files,
            raw_files,
            clinical_label=clinical_label,
            age_override=patient_age_years,
            sex_override=patient_sex,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    case = PatientCase(
        id=ingested.case_id,
        anonymous_code=ingested.anonymous_code,
        clinical_label=clinical_label.strip() or f"{ingested.modality} — {ingested.series_description}",
        modality=ingested.modality,
        mri_sequence=ingested.mri_sequence,
        patient_age_years=ingested.patient_age_years,
        patient_age_band=ingested.patient_age_band,
        patient_sex=ingested.patient_sex,
        glasgow_coma_scale=max(3, min(15, glasgow_coma_scale)),
        study_description=ingested.study_description,
        series_description=ingested.series_description,
        manufacturer=ingested.manufacturer,
        num_slices=ingested.num_slices,
        rows=ingested.rows,
        cols=ingested.cols,
        pixel_spacing_y=ingested.pixel_spacing_y,
        pixel_spacing_x=ingested.pixel_spacing_x,
        slice_thickness_mm=ingested.slice_thickness_mm,
        default_window_width=ingested.default_window_width,
        default_window_level=ingested.default_window_level,
        dicom_dir=ingested.dicom_dir,
        volume_cache_path=ingested.volume_cache_path,
        anonymization_report_json=json.dumps(ingested.anonymization_report),
        status="ingested",
        is_demo=False,
    )
    db.add(case)
    db.commit()
    db.refresh(case)

    if auto_analyze:
        await persist_analysis_and_report(db, case)
        db.refresh(case)

    return serialize_case_detail(case)


@router.post("/seed-demo", response_model=DemoSeedResponse)
async def seed_demo_cases(db: Session = Depends(get_db)):
    created: list[PatientCaseSummary] = []
    demo_series = await run_in_threadpool(generate_all_demo_series)
    for raw_files, meta in demo_series:
        ingested = await run_in_threadpool(
            ingest_dicom_files,
            raw_files,
            clinical_label=meta["clinical_label"],
            age_override=meta["patient_age_years"],
            sex_override=meta["patient_sex"],
        )
        case = PatientCase(
            id=ingested.case_id,
            anonymous_code=ingested.anonymous_code,
            clinical_label=meta["clinical_label"],
            modality=ingested.modality,
            mri_sequence=ingested.mri_sequence,
            patient_age_years=ingested.patient_age_years,
            patient_age_band=ingested.patient_age_band,
            patient_sex=ingested.patient_sex,
            glasgow_coma_scale=meta["glasgow_coma_scale"],
            study_description=ingested.study_description,
            series_description=ingested.series_description,
            manufacturer=ingested.manufacturer,
            num_slices=ingested.num_slices,
            rows=ingested.rows,
            cols=ingested.cols,
            pixel_spacing_y=ingested.pixel_spacing_y,
            pixel_spacing_x=ingested.pixel_spacing_x,
            slice_thickness_mm=ingested.slice_thickness_mm,
            default_window_width=ingested.default_window_width,
            default_window_level=ingested.default_window_level,
            dicom_dir=ingested.dicom_dir,
            volume_cache_path=ingested.volume_cache_path,
            anonymization_report_json=json.dumps(ingested.anonymization_report),
            status="ingested",
            is_demo=True,
        )
        db.add(case)
        db.commit()
        db.refresh(case)
        await persist_analysis_and_report(db, case)
        db.refresh(case)
        created.append(serialize_case_summary(case))

    return DemoSeedResponse(
        created_cases=created,
        message=f"{len(created)} séries DICOM de démonstration (CT IPH+IVH, CT SDH, IRM SWI) importées, anonymisées et analysées.",
    )


@router.get("/{case_id}", response_model=PatientCaseDetail)
def get_case(case_id: str, db: Session = Depends(get_db)):
    case = db.query(PatientCase).filter(PatientCase.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Dossier patient introuvable.")
    return serialize_case_detail(case)


@router.patch("/{case_id}", response_model=PatientCaseDetail)
def update_case_clinical_params(case_id: str, payload: ClinicalParamsUpdate, db: Session = Depends(get_db)):
    case = db.query(PatientCase).filter(PatientCase.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Dossier patient introuvable.")

    if payload.clinical_label is not None:
        case.clinical_label = payload.clinical_label.strip() or case.clinical_label
    if payload.patient_age_years is not None:
        case.patient_age_years = payload.patient_age_years
        case.patient_age_band = age_to_band(payload.patient_age_years)
    if payload.patient_sex is not None:
        case.patient_sex = payload.patient_sex
    if payload.glasgow_coma_scale is not None:
        case.glasgow_coma_scale = payload.glasgow_coma_scale

    # Immediately recompute ICH score on the latest analysis if present
    if case.analyses:
        latest = case.analyses[0]
        ich = compute_ich_score(
            glasgow_coma_scale=case.glasgow_coma_scale,
            volume_ml=latest.volume_ml,
            ivh_present=latest.ivh_present,
            infratentorial=latest.infratentorial,
            patient_age_years=case.patient_age_years,
            hemorrhage_detected=latest.hemorrhage_detected,
        )
        latest.ich_score = ich["total_score"]
        latest.ich_score_breakdown_json = json.dumps(ich)
        latest.estimated_30d_mortality_pct = ich["estimated_30d_mortality_pct"]

    db.commit()
    db.refresh(case)
    return serialize_case_detail(case)


@router.delete("/{case_id}")
def delete_case(case_id: str, db: Session = Depends(get_db)):
    case = db.query(PatientCase).filter(PatientCase.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Dossier patient introuvable.")

    case_dir = Path(case.dicom_dir).parent
    db.delete(case)
    db.commit()

    if case_dir.exists() and case_dir.name == case_id:
        shutil.rmtree(case_dir, ignore_errors=True)

    return {"deleted": True, "case_id": case_id}
