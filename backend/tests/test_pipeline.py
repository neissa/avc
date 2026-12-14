"""Tests complets du pipeline NeuroHemo AI (DICOM, Anonymisation, Analyse CT/IRM, API, Export PDF/JSON)."""

from __future__ import annotations

import io
from pathlib import Path
import sys
import zipfile

from fastapi.testclient import TestClient
import pydicom
import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.database import init_db
from app.main import app
from app.services.sample_dicom_generator import (
    generate_ct_iph_ivh_series,
    generate_ct_sdh_series,
    generate_mri_swi_iph_series,
)


@pytest.fixture(scope="module")
def client():
    init_db()
    with TestClient(app) as c:
        yield c


def test_health_and_capabilities(client: TestClient):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    cap = client.get("/api/capabilities")
    assert cap.status_code == 200
    body = cap.json()
    assert body["app_name"] == "NeuroHemo AI"
    assert "local_template" in body["configured_llm_providers"]


def test_dicom_upload_anonymization_and_ct_iph_ivh_analysis(client: TestClient):
    raw_files, meta = generate_ct_iph_ivh_series()
    # Pack into a .zip to test ZIP archive ingestion too
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, content in raw_files:
            zf.writestr(fname, content)
    zbuf.seek(0)

    resp = client.post(
        "/api/cases/upload",
        files=[("files", ("ct_iph_ivh.zip", zbuf.getvalue(), "application/zip"))],
        data={
            "clinical_label": meta["clinical_label"],
            "glasgow_coma_scale": str(meta["glasgow_coma_scale"]),
            "auto_analyze": "true",
        },
    )
    assert resp.status_code == 200, resp.text
    detail = resp.json()
    case_id = detail["id"]

    try:
        assert detail["modality"] == "CT"
        assert detail["num_slices"] == 24
        assert detail["anonymous_code"].startswith("ANON-CT-")
        assert detail["anonymization_summary"]["hipaa_rgpd_compliant"] is True
        assert "PatientName" in detail["anonymization_summary"]["tags_scrubbed"]

        # Verify anonymized DICOM on disk no longer contains original patient name
        saved_dcm = Path(BACKEND_ROOT / "storage" / "cases" / case_id / "dicom" / "slice_0001.dcm")
        assert saved_dcm.is_file()
        ds = pydicom.dcmread(str(saved_dcm))
        assert str(ds.PatientName) == detail["anonymous_code"]
        assert "MARTIN" not in str(ds.PatientName).upper()
        assert "InstitutionName" not in ds

        # Verify AI analysis results for CT IPH + IVH + MLS
        analysis = detail["latest_analysis"]
        assert analysis is not None
        assert analysis["hemorrhage_detected"] is True
        assert analysis["primary_subtype"] == "IPH"
        assert analysis["volume_ml"] > 5.0
        assert analysis["volume_abc2_ml"] > 5.0
        assert analysis["ivh_present"] is True
        assert analysis["midline_shift_mm"] >= 2.0
        assert analysis["mean_hu"] is not None and 50.0 <= analysis["mean_hu"] <= 95.0
        assert analysis["ich_score"] >= 2

        # Verify viewer slice endpoint
        sl_resp = client.get(f"/api/cases/{case_id}/slices/{analysis['key_slice_index']}")
        assert sl_resp.status_code == 200
        sl_data = sl_resp.json()
        assert sl_data["unit"] == "HU"
        assert sl_data["mask_uint8_b64"] is not None

        # Verify live ICH score update when changing GCS & age
        patch_resp = client.patch(
            f"/api/cases/{case_id}",
            json={"glasgow_coma_scale": 4, "patient_age_years": 84},
        )
        assert patch_resp.status_code == 200
        updated_ich = patch_resp.json()["latest_analysis"]["ich_score"]
        assert updated_ich > analysis["ich_score"]

        # Verify JSON & PDF export
        j_resp = client.get(f"/api/cases/{case_id}/export/json")
        assert j_resp.status_code == 200
        assert j_resp.json()["id"] == case_id

        pdf_resp = client.get(f"/api/cases/{case_id}/export/pdf")
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"] == "application/pdf"
        assert pdf_resp.content.startswith(b"%PDF")
        assert len(pdf_resp.content) > 5000
    finally:
        client.delete(f"/api/cases/{case_id}")


def test_ct_sdh_and_mri_swi_detection(client: TestClient):
    # Test CT SDH
    sdh_files, sdh_meta = generate_ct_sdh_series()
    resp_sdh = client.post(
        "/api/cases/upload",
        files=[("files", (fn, b, "application/dicom")) for fn, b in sdh_files],
        data={"clinical_label": sdh_meta["clinical_label"], "auto_analyze": "true"},
    )
    assert resp_sdh.status_code == 200, resp_sdh.text
    sdh_detail = resp_sdh.json()
    sdh_id = sdh_detail["id"]

    # Test MRI SWI IPH
    mri_files, mri_meta = generate_mri_swi_iph_series()
    resp_mri = client.post(
        "/api/cases/upload",
        files=[("files", (fn, b, "application/dicom")) for fn, b in mri_files],
        data={"clinical_label": mri_meta["clinical_label"], "auto_analyze": "true"},
    )
    assert resp_mri.status_code == 200, resp_mri.text
    mri_detail = resp_mri.json()
    mri_id = mri_detail["id"]

    try:
        assert sdh_detail["latest_analysis"]["hemorrhage_detected"] is True
        assert sdh_detail["latest_analysis"]["primary_subtype"] == "SDH"
        assert sdh_detail["latest_analysis"]["volume_ml"] > 5.0

        assert mri_detail["modality"] == "MR"
        assert mri_detail["mri_sequence"] == "SWI"
        assert mri_detail["latest_analysis"]["hemorrhage_detected"] is True
        assert mri_detail["latest_analysis"]["primary_subtype"] == "IPH"
        assert mri_detail["latest_analysis"]["volume_ml"] > 4.0
        assert mri_detail["latest_analysis"]["signal_ratio"] is not None
        assert mri_detail["latest_analysis"]["signal_ratio"] < 0.5

        # Verify chronic / old hemorrhagic incidents detected on MRI SWI (CMB + cSS)
        chronic = mri_detail["latest_analysis"]["chronic_findings"]
        chronic_codes = {cf["code"] for cf in chronic}
        assert "CMB" in chronic_codes, f"Expected CMB in {chronic}"
        assert "CSS" in chronic_codes, f"Expected CSS in {chronic}"

        # Verify PDF export succeeds with chronic findings table
        pdf_mri = client.get(f"/api/cases/{mri_id}/export/pdf")
        assert pdf_mri.status_code == 200
        assert pdf_mri.content.startswith(b"%PDF")
    finally:
        client.delete(f"/api/cases/{sdh_id}")
        client.delete(f"/api/cases/{mri_id}")


def test_reject_non_dicom_upload(client: TestClient):
    resp = client.post(
        "/api/cases/upload",
        files=[("files", ("not_a_dicom.png", b"\x89PNG\r\n\x1a\nfake", "image/png"))],
    )
    assert resp.status_code == 400
    assert "DICOM" in resp.json()["detail"]
