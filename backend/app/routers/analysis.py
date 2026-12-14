from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse, Response
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import ClinicalReport, PatientCase
from app.routers.cases import (
    persist_analysis_and_report,
    serialize_analysis,
    serialize_case_detail,
    serialize_report,
)
from app.schemas import AnalysisOut, ClinicalReportOut, ReportGenerateRequest, ReportNotesUpdate
from app.services.analysis_pipeline import load_segmentation_mask
from app.services.dicom_service import load_cached_volume
from app.services.llm_report_service import generate_clinical_report
from app.services.pdf_export_service import build_clinical_pdf


router = APIRouter(prefix="/api/cases", tags=["Analyse IA & Rapports cliniques"])


@router.post("/{case_id}/analyze", response_model=AnalysisOut)
async def run_analysis_endpoint(case_id: str, db: Session = Depends(get_db)):
    case = db.query(PatientCase).filter(PatientCase.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Dossier patient introuvable.")
    analysis_row, _ = await persist_analysis_and_report(db, case)
    return serialize_analysis(analysis_row)


@router.post("/{case_id}/report", response_model=ClinicalReportOut)
async def regenerate_report_endpoint(
    case_id: str,
    payload: ReportGenerateRequest,
    db: Session = Depends(get_db),
):
    case = db.query(PatientCase).filter(PatientCase.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Dossier patient introuvable.")
    if not case.analyses:
        raise HTTPException(status_code=400, detail="Veuillez d'abord lancer l'analyse IA du dossier.")

    latest_analysis = serialize_analysis(case.analyses[0]).model_dump()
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
    explicit_llm = (payload.provider or "").lower().strip() in ("gemini", "openai", "ollama")
    try:
        rep = await generate_clinical_report(
            case_info,
            latest_analysis,
            preferred_provider=payload.provider,
            strict_provider=explicit_llm,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    existing_notes = (
        payload.clinician_notes
        if payload.clinician_notes is not None
        else (case.reports[0].clinician_notes if case.reports else "")
    )
    report_row = ClinicalReport(
        case_id=case.id,
        analysis_id=case.analyses[0].id,
        provider_used=rep["provider_used"],
        model_name=rep["model_name"],
        sections_json=json.dumps(rep["sections"], ensure_ascii=False),
        full_markdown=rep["full_markdown"],
        clinician_notes=existing_notes,
    )
    db.add(report_row)
    db.commit()
    db.refresh(report_row)
    return serialize_report(report_row)


@router.patch("/{case_id}/report/notes", response_model=ClinicalReportOut)
def update_report_notes(case_id: str, payload: ReportNotesUpdate, db: Session = Depends(get_db)):
    case = db.query(PatientCase).filter(PatientCase.id == case_id).first()
    if not case or not case.reports:
        raise HTTPException(status_code=404, detail="Rapport clinique introuvable pour ce dossier.")
    report_row = case.reports[0]
    report_row.clinician_notes = payload.clinician_notes
    db.commit()
    db.refresh(report_row)
    return serialize_report(report_row)


@router.get("/{case_id}/export/json")
def export_case_json(case_id: str, db: Session = Depends(get_db)):
    case = db.query(PatientCase).filter(PatientCase.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Dossier patient introuvable.")
    detail = serialize_case_detail(case).model_dump(mode="json")
    return JSONResponse(
        content=detail,
        headers={
            "Content-Disposition": f'attachment; filename="NeuroHemo_{case.anonymous_code}.json"'
        },
    )


@router.get("/{case_id}/export/pdf")
def export_case_pdf(case_id: str, db: Session = Depends(get_db)):
    case = db.query(PatientCase).filter(PatientCase.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Dossier patient introuvable.")
    if not case.analyses or not case.reports:
        raise HTTPException(status_code=400, detail="Le dossier doit être analysé avant export PDF.")

    detail = serialize_case_detail(case).model_dump(mode="json")
    analysis_dict = detail["latest_analysis"]
    report_dict = detail["latest_report"]

    key_slice_arr = None
    key_mask_arr = None
    try:
        volume, _ = load_cached_volume(case.volume_cache_path)
        k = int(analysis_dict["key_slice_index"])
        key_slice_arr = volume[k]
        mask_vol = load_segmentation_mask(case.analyses[0].mask_path)
        if mask_vol is not None and k < mask_vol.shape[0]:
            key_mask_arr = mask_vol[k]
    except Exception:
        pass

    pdf_bytes = build_clinical_pdf(
        case_info=detail,
        analysis=analysis_dict,
        report=report_dict,
        key_slice_arr=key_slice_arr,
        key_mask_arr=key_mask_arr,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="NeuroHemo_{case.anonymous_code}.pdf"'
        },
    )
