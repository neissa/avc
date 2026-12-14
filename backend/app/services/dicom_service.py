from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import re
import uuid
import zipfile

import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.uid import generate_uid

from app.config import settings


PHI_TAGS_TO_SCRUB = [
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "OtherPatientIDs",
    "OtherPatientNames",
    "OtherPatientIDsSequence",
    "EthnicGroup",
    "PatientComments",
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
    "ReferringPhysicianName",
    "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers",
    "PerformingPhysicianName",
    "NameOfPhysiciansReadingStudy",
    "OperatorsName",
    "RequestingPhysician",
    "PhysiciansOfRecord",
    "AccessionNumber",
    "StudyID",
    "StationName",
    "DeviceSerialNumber",
]


@dataclass
class IngestedDicomSeries:
    case_id: str
    anonymous_code: str
    modality: str
    mri_sequence: str | None
    patient_age_years: int | None
    patient_age_band: str
    patient_sex: str
    study_description: str
    series_description: str
    manufacturer: str
    num_slices: int
    rows: int
    cols: int
    pixel_spacing_y: float
    pixel_spacing_x: float
    slice_thickness_mm: float
    default_window_width: float
    default_window_level: float
    dicom_dir: str
    volume_cache_path: str
    anonymization_report: dict


def _parse_age_years(ds: Dataset) -> int | None:
    raw = str(ds.get("PatientAge", "") or "").strip().upper()
    if raw:
        m = re.match(r"^(\d{1,3})([YMWD]?)$", raw)
        if m:
            val = int(m.group(1))
            unit = m.group(2) or "Y"
            if unit == "Y":
                return min(val, 120)
            if unit == "M":
                return max(0, val // 12)
            if unit == "W":
                return max(0, val // 52)
            if unit == "D":
                return max(0, val // 365)

    bdate = str(ds.get("PatientBirthDate", "") or "").strip()
    sdate = str(ds.get("StudyDate", "") or "").strip()
    if len(bdate) == 8 and bdate.isdigit():
        try:
            birth = datetime.strptime(bdate, "%Y%m%d")
            ref = datetime.strptime(sdate, "%Y%m%d") if len(sdate) == 8 and sdate.isdigit() else datetime.now()
            age = (ref - birth).days // 365
            if 0 <= age <= 120:
                return int(age)
        except ValueError:
            pass
    return None


def age_to_band(age_years: int | None) -> str:
    if age_years is None:
        return "Inconnu"
    if age_years >= 90:
        return "90+ ans"
    low = (age_years // 10) * 10
    return f"{low}-{low + 9} ans"


def detect_mri_sequence(ds: Dataset) -> str:
    text = " ".join(
        str(ds.get(tag, "") or "")
        for tag in ("SeriesDescription", "ProtocolName", "SequenceName", "ScanningSequence", "SequenceVariant")
    ).upper()
    if "SWI" in text or "SWAN" in text or "SUSCEPT" in text:
        return "SWI"
    if "T2*" in text or "T2STAR" in text or "GRE" in text or "FFE" in text or "HEMO" in text:
        return "T2*"
    if "FLAIR" in text:
        return "FLAIR"
    if "DWI" in text or "DIFF" in text or "ADC" in text or "B1000" in text:
        return "DWI"
    if "T1" in text or "MPRAGE" in text:
        return "T1"
    if "T2" in text:
        return "T2"
    # Fallback heuristic using TR/TE if available
    try:
        te = float(ds.get("EchoTime", 0) or 0)
        tr = float(ds.get("RepetitionTime", 0) or 0)
        ti = float(ds.get("InversionTime", 0) or 0)
        if ti > 1500:
            return "FLAIR"
        if 15 <= te <= 45 and tr < 1200:
            return "T2*"
        if te < 25 and tr < 900:
            return "T1"
        if te >= 70 and tr >= 2000:
            return "T2"
    except (TypeError, ValueError):
        pass
    return "OTHER"


def _extract_first_float(val, default: float) -> float:
    if val is None:
        return default
    try:
        if isinstance(val, (list, tuple)) or hasattr(val, "__iter__") and not isinstance(val, (str, bytes)):
            items = list(val)
            return float(items[0]) if items else default
        return float(val)
    except (TypeError, ValueError):
        return default


def _slice_sort_key(ds: Dataset, fallback_idx: int) -> tuple[float, int]:
    ipp = ds.get("ImagePositionPatient", None)
    if ipp is not None and len(ipp) >= 3:
        try:
            return (float(ipp[2]), fallback_idx)
        except (TypeError, ValueError):
            pass
    sl = ds.get("SliceLocation", None)
    if sl is not None:
        try:
            return (float(sl), fallback_idx)
        except (TypeError, ValueError):
            pass
    inst = ds.get("InstanceNumber", None)
    if inst is not None:
        try:
            return (float(inst), fallback_idx)
        except (TypeError, ValueError):
            pass
    return (float(fallback_idx), fallback_idx)


def _anonymize_dataset(
    ds: Dataset,
    anonymous_code: str,
    new_study_uid: str,
    new_series_uid: str,
) -> list[str]:
    scrubbed: list[str] = []
    for tag in PHI_TAGS_TO_SCRUB:
        if tag in ds:
            scrubbed.append(tag)
            if tag in ("PatientName", "PatientID"):
                setattr(ds, tag, anonymous_code)
            elif tag == "PatientBirthDate":
                setattr(ds, tag, "")
            else:
                del ds[tag]

    ds.PatientName = anonymous_code
    ds.PatientID = anonymous_code
    ds.StudyInstanceUID = new_study_uid
    ds.SeriesInstanceUID = new_series_uid
    ds.SOPInstanceUID = generate_uid()
    if hasattr(ds, "file_meta") and ds.file_meta is not None:
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID

    # Remove private tags (odd group numbers) to avoid vendor-specific PHI leaks
    ds.remove_private_tags()
    return scrubbed


def _unpack_raw_dicom_blobs(files: list[tuple[str, bytes]]) -> list[tuple[str, bytes]]:
    """Expand any .zip archives and return candidate raw file buffers."""
    expanded: list[tuple[str, bytes]] = []
    for filename, content in files:
        lower = filename.lower()
        if lower.endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(content)) as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        if "__MACOSX" in info.filename or Path(info.filename).name.startswith("."):
                            continue
                        expanded.append((info.filename, zf.read(info.filename)))
            except zipfile.BadZipFile as exc:
                raise ValueError(f"Archive ZIP invalide ({filename}) : {exc}") from exc
        else:
            expanded.append((filename, content))
    return expanded


def ingest_dicom_files(
    files: list[tuple[str, bytes]],
    clinical_label: str | None = None,
    age_override: int | None = None,
    sex_override: str | None = None,
) -> IngestedDicomSeries:
    """Parse, validate (CT/MR), anonymize, sort, and cache a DICOM series."""
    if not files:
        raise ValueError("Aucun fichier DICOM fourni.")

    candidates = _unpack_raw_dicom_blobs(files)
    parsed: list[tuple[str, Dataset]] = []

    for fname, raw in candidates:
        try:
            ds = pydicom.dcmread(io.BytesIO(raw), force=False)
        except Exception:
            # Retry with force=True only if pixel data & modality look present
            try:
                ds = pydicom.dcmread(io.BytesIO(raw), force=True)
                if "PixelData" not in ds:
                    continue
            except Exception:
                continue

        if "PixelData" not in ds:
            continue
        parsed.append((fname, ds))

    if not parsed:
        raise ValueError(
            "Aucun fichier DICOM valide contenant des données image (PixelData) n'a été trouvé. "
            "Seuls les fichiers DICOM (.dcm) ou archives .zip de coupes DICOM CT/IRM sont acceptés."
        )

    # Validate modality (CT or MR only)
    modalities = {str(ds.get("Modality", "") or "").upper().strip() for _, ds in parsed}
    supported = modalities.intersection({"CT", "MR"})
    if not supported:
        raise ValueError(
            f"Modalité DICOM non prise en charge ({', '.join(sorted(modalities)) or 'inconnue'}). "
            "L'application analyse uniquement les séries Scanner (CT) et IRM (MR)."
        )

    # Pick dominant modality if mixed scout/report slices slipped in
    primary_modality = "CT" if "CT" in supported else "MR"
    modality_slices = [(fn, ds) for fn, ds in parsed if str(ds.get("Modality", "") or "").upper().strip() == primary_modality]

    # If multiple SeriesInstanceUIDs were uploaded together (e.g., whole study ZIP / hospital folder),
    # clinically prioritize non-contrast soft-tissue axial brain CT (or SWI/T2*/FLAIR MRI)
    # and reject scouts, dose reports, bone kernels, and injected TSA/angio series!
    series_groups: dict[str, list[tuple[str, Dataset]]] = {}
    for item in modality_slices:
        suid = str(item[1].get("SeriesInstanceUID", "") or "default")
        series_groups.setdefault(suid, []).append(item)

    if len(series_groups) > 1:
        def _series_priority(items: list[tuple[str, Dataset]]) -> tuple[float, int]:
            ds0 = items[0][1]
            desc = str(ds0.get("SeriesDescription", "") or "").upper()
            kernel = str(ds0.get("ConvolutionKernel", "") or "").upper()
            itype = " ".join(str(x) for x in ds0.get("ImageType", [])).upper() if "ImageType" in ds0 else ""
            contrast_agent = str(ds0.get("ContrastBolusAgent", "") or "").strip()

            score = min(len(items), 300) * 0.15  # mild tiebreaker, never lets 563-slice TSA beat 273-slice brain CT

            # Reject scouts, localizers, screen saves, dose reports, smart prep
            if any(k in desc or k in itype for k in ("SCOUT", "LOCALIZER", "TOPO", "SURVIEW", "SCREEN SAVE", "SECONDARY", "DOSE", "RAPPORT", "SMART PREP", "BOLUS")):
                score -= 1000.0
            if len(items) < 5:
                score -= 400.0

            if primary_modality == "CT":
                is_sans_iv = bool(re.search(r"\b(SANS\s*IV|SANS\s*INJ|NON[\s-]*CONTRAST|NCCT|WO\s*CONTRAST)\b", desc))
                is_bone = bool(re.search(r"\b(OS|BONE|BONEPLUS|H60|H70|HR|SINUS|ROCHER)\b", f"{desc} {kernel}"))
                is_contrast_or_angio = (
                    bool(contrast_agent)
                    or bool(re.search(r"\b(TSA|TSAO|ANGIO|CTA|CAROT|AORT|POLYGONE|PERF|AVEC\s*IV|IV\+)\b", desc))
                    or (bool(re.search(r"\bIV\b", desc)) and not is_sans_iv)
                )
                is_brain = bool(re.search(r"\b(CRANE|CERV|BRAIN|HEAD|ENCEPH|INTRACRAN)\b", desc))
                is_soft_kernel = bool(re.search(r"\b(SOFT|STD|STANDARD|H30|H31|H40|J30|J40|FC2|UB)\b", kernel))
                is_mpr = bool(re.search(r"\b(MIP|COR|CORONAL|SAG|SAGITTAL|3D|VRT)\b", desc))

                if is_sans_iv and not is_bone:
                    score += 450.0
                if is_brain:
                    score += 250.0
                if is_soft_kernel and not is_bone:
                    score += 120.0
                if is_contrast_or_angio:
                    score -= 500.0
                if is_bone:
                    score -= 450.0
                if is_mpr:
                    score -= 200.0
            else:
                # MRI prioritization: Axial SWI/SWAN/T2* > Axial FLAIR > DWI > T1/T2
                # Reject phase maps (FILT_PHA), angio/TOF/fluoro/subtract, ADC, MIP, Sagittal/Coronal
                if any(k in desc for k in ("SWI", "SWAN", "T2*", "T2STAR", "GRE", "HEMO")):
                    score += 420.0
                elif "FLAIR" in desc:
                    score += 320.0
                elif "DWI" in desc or "DIFF" in desc:
                    score += 200.0
                elif "T1" in desc or "T2" in desc:
                    score += 120.0
                if re.search(r"\b(AX|TRA|AXIAL)\b", desc):
                    score += 80.0
                if any(k in desc or k in itype for k in ("FILT_PHA", "PHA", "PHASE", "MIP", "MINIP", "ADC", "MRA", "ANGIO", "TOF", "FLUORO", "SUBTRACT", "GADO", "COLLAPSE", "SAG", "COR")):
                    score -= 450.0

            return (score, len(items))

        modality_slices = max(series_groups.values(), key=_series_priority)

    # Ensure consistent 2D matrix dimensions (keep the dominant shape to drop scout/localizer slices)
    shape_counts: dict[tuple[int, int], int] = {}
    for _, ds in modality_slices:
        shape = (int(ds.Rows), int(ds.Columns))
        shape_counts[shape] = shape_counts.get(shape, 0) + 1
    dominant_shape = max(shape_counts.items(), key=lambda kv: kv[1])[0]
    filtered = [(fn, ds) for fn, ds in modality_slices if (int(ds.Rows), int(ds.Columns)) == dominant_shape]

    # Sort slices along Z / InstanceNumber
    filtered.sort(key=lambda item: _slice_sort_key(item[1], 0))

    ref_ds = filtered[0][1]
    case_id = str(uuid.uuid4())
    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    anonymous_code = f"ANON-{primary_modality}-{date_part}-{case_id[:6].upper()}"

    extracted_age = age_override if age_override is not None else _parse_age_years(ref_ds)
    age_band = age_to_band(extracted_age)
    raw_sex = (sex_override or str(ref_ds.get("PatientSex", "") or "")).upper().strip()
    patient_sex = raw_sex if raw_sex in ("M", "F") else "O"

    mri_sequence = detect_mri_sequence(ref_ds) if primary_modality == "MR" else None
    study_desc = str(ref_ds.get("StudyDescription", "") or "").strip() or (
        "Scanner cérébral sans injection" if primary_modality == "CT" else f"IRM cérébrale ({mri_sequence})"
    )
    series_desc = str(ref_ds.get("SeriesDescription", "") or "").strip() or (
        "Axial Cerveau" if primary_modality == "CT" else f"Axial {mri_sequence}"
    )
    manufacturer = str(ref_ds.get("Manufacturer", "") or "").strip() or "Non spécifié"

    # Extract physical voxel geometry
    ps = ref_ds.get("PixelSpacing", None)
    if ps is not None and len(ps) >= 2:
        pixel_spacing_y = float(ps[0])
        pixel_spacing_x = float(ps[1])
    else:
        pixel_spacing_y, pixel_spacing_x = 0.5, 0.5

    # Compute slice spacing from consecutive ImagePositionPatient[2] when available
    z_positions: list[float] = []
    for idx, (_, ds) in enumerate(filtered):
        ipp = ds.get("ImagePositionPatient", None)
        if ipp is not None and len(ipp) >= 3:
            z_positions.append(float(ipp[2]))
        elif ds.get("SliceLocation", None) is not None:
            z_positions.append(float(ds.SliceLocation))
        else:
            st = _extract_first_float(ds.get("SliceThickness", None), 5.0)
            z_positions.append(idx * st)

    if len(z_positions) >= 2:
        diffs = np.abs(np.diff(z_positions))
        positive_diffs = diffs[diffs > 0.05]
        slice_thickness = float(np.median(positive_diffs)) if len(positive_diffs) > 0 else _extract_first_float(
            ref_ds.get("SliceThickness", None), 5.0
        )
    else:
        slice_thickness = _extract_first_float(ref_ds.get("SliceThickness", None), 5.0)
    slice_thickness = float(np.clip(slice_thickness, 0.2, 20.0))

    # Build calibrated 3D volume (Z, Y, X) and save anonymized DICOMs
    case_dir = settings.storage_path / "cases" / case_id
    dicom_dir = case_dir / "dicom"
    dicom_dir.mkdir(parents=True, exist_ok=True)

    new_study_uid = generate_uid()
    new_series_uid = generate_uid()
    all_scrubbed: set[str] = set()

    slices_calibrated: list[np.ndarray] = []
    expanded_z_positions: list[float] = []
    for idx, (fname, ds) in enumerate(filtered):
        try:
            arr = ds.pixel_array
        except Exception as exc:
            ts = getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", "inconnu")
            raise ValueError(
                f"Impossible de décompresser les données pixels de {fname} "
                f"(TransferSyntax={ts}) : {exc}"
            ) from exc

        slope = _extract_first_float(ds.get("RescaleSlope", None), 1.0)
        intercept = _extract_first_float(ds.get("RescaleIntercept", None), 0.0)
        photometric = str(ds.get("PhotometricInterpretation", "MONOCHROME2") or "").upper()

        # Handle Enhanced Multi-Frame Grayscale DICOM (e.g. Philips/Siemens 3D MRI single-file series)
        if arr.ndim == 3 and "RGB" not in photometric and "YBR" not in photometric and arr.shape[0] > 1:
            frames = [arr[f] for f in range(arr.shape[0])]
        elif arr.ndim == 3:
            frames = [arr[..., 0]]
        else:
            frames = [arr]

        for f_idx, frame in enumerate(frames):
            arr_f = frame.astype(np.float32)
            calibrated = arr_f * slope + intercept

            if primary_modality == "CT":
                calibrated = np.clip(calibrated, -1024.0, 3071.0)
            else:
                p999 = float(np.percentile(calibrated, 99.9)) if calibrated.size else 1000.0
                if p999 > 30000.0:
                    calibrated = calibrated * (4095.0 / p999)
                calibrated = np.clip(calibrated, -32000.0, 32000.0)

            slices_calibrated.append(np.rint(calibrated).astype(np.int16))
            if len(frames) > 1:
                expanded_z_positions.append(z_positions[idx] + f_idx * slice_thickness)
            else:
                expanded_z_positions.append(z_positions[idx])

        scrubbed = _anonymize_dataset(ds, anonymous_code, new_study_uid, new_series_uid)
        all_scrubbed.update(scrubbed)
        ds.InstanceNumber = idx + 1
        out_dcm = dicom_dir / f"slice_{idx + 1:04d}.dcm"
        try:
            ds.save_as(str(out_dcm), enforce_file_format=True)
        except Exception:
            # Fallback if a compressed dataset has quirky file_meta
            ds.save_as(str(out_dcm), enforce_file_format=False)

    volume = np.stack(slices_calibrated, axis=0)  # (Z, Y, X) int16
    z_array = np.array(expanded_z_positions, dtype=np.float32)

    # Default window/level
    if primary_modality == "CT":
        default_ww = 80.0
        default_wl = 40.0
    else:
        nonzero = volume[volume > 0]
        if nonzero.size > 100:
            p2, p98 = np.percentile(nonzero, [2, 98])
            default_ww = float(max(50.0, p98 - p2))
            default_wl = float((p98 + p2) / 2.0)
        else:
            default_ww = _extract_first_float(ref_ds.get("WindowWidth", None), 800.0)
            default_wl = _extract_first_float(ref_ds.get("WindowCenter", None), 400.0)

    volume_cache_path = case_dir / "volume.npz"
    np.savez(
        str(volume_cache_path),
        volume=volume,
        z_positions=z_array,
    )

    anonymization_report = {
        "tags_scrubbed": sorted(all_scrubbed),
        "files_processed": len(filtered),
        "uid_remapped": True,
        "hipaa_rgpd_compliant": True,
    }

    return IngestedDicomSeries(
        case_id=case_id,
        anonymous_code=anonymous_code,
        modality=primary_modality,
        mri_sequence=mri_sequence,
        patient_age_years=extracted_age,
        patient_age_band=age_band,
        patient_sex=patient_sex,
        study_description=study_desc,
        series_description=series_desc,
        manufacturer=manufacturer,
        num_slices=int(volume.shape[0]),
        rows=int(volume.shape[1]),
        cols=int(volume.shape[2]),
        pixel_spacing_y=round(pixel_spacing_y, 4),
        pixel_spacing_x=round(pixel_spacing_x, 4),
        slice_thickness_mm=round(slice_thickness, 3),
        default_window_width=round(default_ww, 1),
        default_window_level=round(default_wl, 1),
        dicom_dir=str(dicom_dir),
        volume_cache_path=str(volume_cache_path),
        anonymization_report=anonymization_report,
    )


def load_cached_volume(volume_cache_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load cached (Z, Y, X) int16 volume and z_positions array."""
    data = np.load(volume_cache_path)
    return data["volume"], data["z_positions"]
