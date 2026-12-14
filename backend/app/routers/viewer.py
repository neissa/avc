from __future__ import annotations

import base64
from collections import OrderedDict
import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
import numpy as np
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import PatientCase
from app.schemas import MidlineSliceOverlay, SliceDataResponse
from app.services.analysis_pipeline import load_segmentation_mask
from app.services.dicom_service import load_cached_volume


router = APIRouter(prefix="/api/cases", tags=["Visualiseur DICOM 2D"])

# Tiny LRU cache (last 4 opened volumes & masks) keyed by (path, mtime) so updated masks always refresh cleanly
_VOLUME_LRU: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()
_MASK_LRU: OrderedDict[tuple[str, float], np.ndarray] = OrderedDict()


def _get_volume_cached(path: str) -> tuple[np.ndarray, np.ndarray]:
    if path in _VOLUME_LRU:
        _VOLUME_LRU.move_to_end(path)
        return _VOLUME_LRU[path]
    vol, zpos = load_cached_volume(path)
    _VOLUME_LRU[path] = (vol, zpos)
    while len(_VOLUME_LRU) > 4:
        _VOLUME_LRU.popitem(last=False)
    return vol, zpos


def _get_mask_cached(path: str) -> np.ndarray | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    key = (path, p.stat().st_mtime)
    if key in _MASK_LRU:
        _MASK_LRU.move_to_end(key)
        return _MASK_LRU[key]
    mask = load_segmentation_mask(path)
    if mask is None:
        return None
    _MASK_LRU[key] = mask
    while len(_MASK_LRU) > 4:
        _MASK_LRU.popitem(last=False)
    return mask


@router.get("/{case_id}/slices/{slice_index}", response_model=SliceDataResponse)
def get_slice_data(case_id: str, slice_index: int, db: Session = Depends(get_db)):
    case = db.query(PatientCase).filter(PatientCase.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Dossier patient introuvable.")

    volume, z_positions = _get_volume_cached(case.volume_cache_path)
    num_slices = int(volume.shape[0])
    if slice_index < 0 or slice_index >= num_slices:
        raise HTTPException(status_code=400, detail=f"Index de coupe hors bornes (0..{num_slices - 1}).")

    sl = np.ascontiguousarray(volume[slice_index], dtype="<i2")
    pixels_b64 = base64.b64encode(sl.tobytes()).decode("ascii")

    mask_b64 = None
    midline_overlay = None
    if case.analyses:
        latest = case.analyses[0]
        mask_vol = _get_mask_cached(latest.mask_path)
        if mask_vol is not None and slice_index < mask_vol.shape[0]:
            m_sl = np.ascontiguousarray(mask_vol[slice_index], dtype=np.uint8)
            mask_b64 = base64.b64encode(m_sl.tobytes()).decode("ascii")
        midline_dict = json.loads(latest.midline_details_json or "{}")
        if str(slice_index) in midline_dict:
            midline_overlay = MidlineSliceOverlay(**midline_dict[str(slice_index)])

    z_pos = float(z_positions[slice_index]) if slice_index < len(z_positions) else slice_index * case.slice_thickness_mm

    return SliceDataResponse(
        case_id=case.id,
        slice_index=slice_index,
        num_slices=num_slices,
        rows=int(sl.shape[0]),
        cols=int(sl.shape[1]),
        modality=case.modality,
        mri_sequence=case.mri_sequence,
        pixel_spacing_y=case.pixel_spacing_y,
        pixel_spacing_x=case.pixel_spacing_x,
        slice_thickness_mm=case.slice_thickness_mm,
        z_position_mm=round(z_pos, 2),
        min_value=float(sl.min()),
        max_value=float(sl.max()),
        default_window_width=case.default_window_width,
        default_window_level=case.default_window_level,
        unit="HU" if case.modality == "CT" else "SI",
        pixels_int16_b64=pixels_b64,
        mask_uint8_b64=mask_b64,
        midline_overlay=midline_overlay,
    )
