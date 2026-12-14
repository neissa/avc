"""Générateur de séries DICOM (.dcm) réalistes CT & IRM pour tests et démonstrations cliniques.

Chaque série générée est conforme au standard DICOM (pydicom FileDataset, Explicit VR Little Endian,
métadonnées géométriques PixelSpacing, SliceThickness, ImagePositionPatient, RescaleSlope/Intercept)
et passe exactement par le même pipeline d'ingestion et d'anonymisation que les examens hospitaliers.
"""

from __future__ import annotations

import io
import numpy as np
from scipy.ndimage import gaussian_filter
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, CTImageStorage, MRImageStorage, generate_uid


def _build_dicom_bytes(
    pixel_array: np.ndarray,
    *,
    modality: str,
    slice_index: int,
    z_mm: float,
    pixel_spacing: float,
    slice_thickness: float,
    study_uid: str,
    series_uid: str,
    study_description: str,
    series_description: str,
    patient_name_raw: str,
    patient_age: str,
    patient_sex: str,
    rescale_intercept: float,
    window_center: float,
    window_width: float,
) -> bytes:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = CTImageStorage if modality == "CT" else MRImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset("demo.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.SpecificCharacterSet = "ISO_IR 192"

    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid

    # Include synthetic PHI so the anonymization pipeline actively scrubs it and logs the audit trail
    ds.PatientName = patient_name_raw
    ds.PatientID = f"HOSP-DEMO-{slice_index:03d}"
    ds.PatientAge = patient_age
    ds.PatientSex = patient_sex
    ds.InstitutionName = "CHU Neuro-Imagerie Demo"
    ds.ReferringPhysicianName = "DR^DEMO^NEURO"
    ds.AccessionNumber = "ACC-998877"

    ds.Modality = modality
    ds.StudyDescription = study_description
    ds.SeriesDescription = series_description
    ds.Manufacturer = "NeuroHemo Phantom Labs"
    ds.StudyDate = "20261210"
    ds.InstanceNumber = slice_index + 1
    ds.SliceThickness = f"{slice_thickness:.2f}"
    ds.SliceLocation = f"{z_mm:.2f}"
    ds.ImagePositionPatient = [f"{-108.8:.2f}", f"{-108.8:.2f}", f"{z_mm:.2f}"]
    ds.ImageOrientationPatient = ["1", "0", "0", "0", "1", "0"]
    ds.PixelSpacing = [f"{pixel_spacing:.4f}", f"{pixel_spacing:.4f}"]

    ds.Rows, ds.Columns = pixel_array.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0  # unsigned stored values shifted by RescaleIntercept

    ds.RescaleSlope = "1"
    ds.RescaleIntercept = f"{rescale_intercept:.1f}"
    ds.WindowCenter = f"{window_center:.1f}"
    ds.WindowWidth = f"{window_width:.1f}"

    stored = np.clip(np.rint(pixel_array - rescale_intercept), 0, 65535).astype(np.uint16)
    ds.PixelData = stored.tobytes()

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def _brain_geometry(rows: int, cols: int, z_norm: float):
    """Return normalized coordinates and smooth cranial/brain anatomy masks for slice z_norm in [-1, 1]."""
    yy, xx = np.mgrid[0:rows, 0:cols]
    cy, cx = rows / 2.0, cols / 2.0
    # Head tapers smoothly near base and vertex
    taper = np.sqrt(max(0.22, 1.0 - 0.68 * (z_norm ** 2)))
    rx_outer = 0.36 * cols * taper
    ry_outer = 0.43 * rows * taper

    r_scalp = np.sqrt(((xx - cx) / (rx_outer * 1.07)) ** 2 + ((yy - cy) / (ry_outer * 1.06)) ** 2)
    r_skull_outer = np.sqrt(((xx - cx) / rx_outer) ** 2 + ((yy - cy) / ry_outer) ** 2)
    r_brain = np.sqrt(((xx - cx) / (rx_outer * 0.89)) ** 2 + ((yy - cy) / (ry_outer * 0.90)) ** 2)

    return yy, xx, cy, cx, rx_outer * 0.89, ry_outer * 0.90, r_scalp, r_skull_outer, r_brain


def generate_ct_iph_ivh_series() -> tuple[list[tuple[str, bytes]], dict]:
    """Cas démo 1 : Scanner CT — Hématome intraparenchymateux capsulo-lenticulaire gauche + IVH + MLS."""
    rng = np.random.default_rng(42)
    num_slices, rows, cols = 24, 256, 256
    pixel_spacing, slice_thickness = 0.85, 5.0
    study_uid, series_uid = generate_uid(), generate_uid()

    files: list[tuple[str, bytes]] = []
    for k in range(num_slices):
        z_norm = (k / (num_slices - 1)) * 2.0 - 1.0  # -1 (base) to +1 (vertex)
        yy, xx, cy, cx, bx, by, r_scalp, r_skull_outer, r_brain = _brain_geometry(rows, cols, z_norm)

        img = np.full((rows, cols), -1000.0, dtype=np.float32)  # Air
        img[r_scalp <= 1.0] = 42.0  # Scalp / soft tissue
        img[r_skull_outer <= 1.0] = 860.0  # Cranial bone
        img[r_brain <= 1.0] = 33.0  # White matter baseline

        # Cortical gray matter ribbon
        cortex = (r_brain <= 1.0) & (r_brain >= 0.82)
        img[cortex] = 39.0
        # Thin peripheral CSF space
        subarach = (r_brain <= 1.0) & (r_brain >= 0.965)
        img[subarach] = 10.0

        # Midline shift effect near the hematoma (slices 7..17): shift ventricles & septum toward patient's right (image left, -X)
        # In standard axial radiological convention: image RIGHT (+X) = patient LEFT!
        hem_z_weight = float(np.exp(-((k - 11.5) / 3.4) ** 2))
        shift_px = -7.2 * hem_z_weight  # ~6.1 mm toward patient right (image left)

        # Lateral ventricles (butterfly-like paired ellipses in mid slices)
        if 7 <= k <= 16:
            vent_scale = float(np.exp(-((k - 11.5) / 3.6) ** 2))
            vcx = cx + shift_px
            v_left_img = (((xx - (vcx - 13.0)) / (9.0 * vent_scale + 2.0)) ** 2 + ((yy - (cy - 2.0)) / (28.0 * vent_scale + 4.0)) ** 2) <= 1.0
            v_right_img = (((xx - (vcx + 13.0)) / (9.0 * vent_scale + 2.0)) ** 2 + ((yy - (cy - 2.0)) / (28.0 * vent_scale + 4.0)) ** 2) <= 1.0
            vent = (v_left_img | v_right_img) & (r_brain <= 0.85)
            img[vent] = 8.0

            # Interhemispheric fissure / falx
            falx = (np.abs(xx - vcx) <= 1.2) & (np.abs(yy - cy) <= by * 0.85) & (r_brain <= 0.94)
            img[falx] = 22.0

            # Intraventricular blood (IVH) in patient's left lateral ventricle (image right side of ventricle)
            if 9 <= k <= 14:
                ivh_region = v_right_img & (yy > cy - 10) & (yy < cy + 16)
                img[ivh_region] = 66.0

        # Deep left capsulo-lenticular hematoma (patient LEFT = image RIGHT: cx + 30)
        if 8 <= k <= 15:
            h_scale = float(np.sqrt(max(0.05, 1.0 - ((k - 11.5) / 4.0) ** 2)))
            hx, hy = cx + 31.0, cy - 3.0
            rx_h, ry_h = 20.0 * h_scale, 26.0 * h_scale
            # Slightly irregular organic border
            angle = np.arctan2(yy - hy, xx - hx)
            wobble = 1.0 + 0.08 * np.sin(3 * angle + k * 0.4) + 0.06 * np.cos(5 * angle)
            dist_h = np.sqrt(((xx - hx) / max(1.0, rx_h)) ** 2 + ((yy - hy) / max(1.0, ry_h)) ** 2) / wobble

            edema = (dist_h <= 1.32) & (dist_h > 0.98) & (r_brain <= 0.90)
            img[edema] = 21.0

            hematoma = (dist_h <= 1.0) & (r_brain <= 0.88)
            img[hematoma] = 73.0 - 10.0 * (dist_h[hematoma] ** 2)

        # Realistic CT smoothing + quantum noise
        img = gaussian_filter(img, sigma=0.8)
        noise = rng.normal(0.0, 2.8, size=(rows, cols)).astype(np.float32)
        img = img + noise * (r_scalp <= 1.05)

        dcm_bytes = _build_dicom_bytes(
            img,
            modality="CT",
            slice_index=k,
            z_mm=k * slice_thickness,
            pixel_spacing=pixel_spacing,
            slice_thickness=slice_thickness,
            study_uid=study_uid,
            series_uid=series_uid,
            study_description="TDM Cérébral sans injection — Urgence AVC",
            series_description="Axial Cerveau 5mm Std",
            patient_name_raw="MARTIN^JEAN-LUC",
            patient_age="068Y",
            patient_sex="M",
            rescale_intercept=-1024.0,
            window_center=40.0,
            window_width=80.0,
        )
        files.append((f"ct_iph_slice_{k + 1:03d}.dcm", dcm_bytes))

    meta = {
        "clinical_label": "CT — Hématome capsulo-lenticulaire gauche + IVH (Démo)",
        "glasgow_coma_scale": 11,
        "patient_age_years": 68,
        "patient_sex": "M",
    }
    return files, meta


def generate_ct_sdh_series() -> tuple[list[tuple[str, bytes]], dict]:
    """Cas démo 2 : Scanner CT — Hématome sous-dural aigu (SDH) hémisphérique droit en croissant."""
    rng = np.random.default_rng(108)
    num_slices, rows, cols = 24, 256, 256
    pixel_spacing, slice_thickness = 0.85, 5.0
    study_uid, series_uid = generate_uid(), generate_uid()

    files: list[tuple[str, bytes]] = []
    for k in range(num_slices):
        z_norm = (k / (num_slices - 1)) * 2.0 - 1.0
        yy, xx, cy, cx, bx, by, r_scalp, r_skull_outer, r_brain = _brain_geometry(rows, cols, z_norm)

        img = np.full((rows, cols), -1000.0, dtype=np.float32)
        img[r_scalp <= 1.0] = 40.0
        img[r_skull_outer <= 1.0] = 870.0
        img[r_brain <= 1.0] = 32.0
        img[(r_brain <= 1.0) & (r_brain >= 0.83)] = 38.0

        sdh_z = float(np.exp(-((k - 13.0) / 4.6) ** 2))
        shift_px = +5.4 * sdh_z  # Patient right (image left) hematoma pushes midline toward patient left (+X)

        if 7 <= k <= 16:
            vent_scale = float(np.exp(-((k - 11.5) / 3.6) ** 2))
            vcx = cx + shift_px
            v_left_img = (((xx - (vcx - 12.0)) / (7.0 * vent_scale + 1.8)) ** 2 + ((yy - cy) / (26.0 * vent_scale + 4.0)) ** 2) <= 1.0
            v_right_img = (((xx - (vcx + 13.5)) / (9.5 * vent_scale + 2.0)) ** 2 + ((yy - cy) / (27.0 * vent_scale + 4.0)) ** 2) <= 1.0
            img[(v_left_img | v_right_img) & (r_brain <= 0.86)] = 8.0
            falx = (np.abs(xx - vcx) <= 1.2) & (np.abs(yy - cy) <= by * 0.85) & (r_brain <= 0.94)
            img[falx] = 22.0

        # Crescentic extra-axial subdural hematoma along right hemisphere (image LEFT: xx < cx)
        if 7 <= k <= 19:
            thick = 0.16 * float(np.sqrt(max(0.08, 1.0 - ((k - 13.0) / 6.5) ** 2)))
            angle = np.arctan2(yy - cy, xx - cx)  # image left is around +/- pi
            is_right_hemi = (xx < cx - 8.0) & (np.abs(yy - cy) < by * 0.78)
            crescent_taper = np.clip(1.0 - ((yy - cy) / (by * 0.78)) ** 2, 0.0, 1.0)
            inner_boundary = 0.99 - thick * np.sqrt(crescent_taper)
            sdh_mask = is_right_hemi & (r_brain <= 0.985) & (r_brain >= inner_boundary)
            img[sdh_mask] = 70.0 - 6.0 * (1.0 - crescent_taper[sdh_mask])

        img = gaussian_filter(img, sigma=0.75)
        img = img + rng.normal(0.0, 2.7, size=(rows, cols)).astype(np.float32) * (r_scalp <= 1.05)

        dcm_bytes = _build_dicom_bytes(
            img,
            modality="CT",
            slice_index=k,
            z_mm=k * slice_thickness,
            pixel_spacing=pixel_spacing,
            slice_thickness=slice_thickness,
            study_uid=study_uid,
            series_uid=series_uid,
            study_description="TDM Cérébral sans injection — Traumatisme / AVC",
            series_description="Axial Cerveau 5mm H31s",
            patient_name_raw="DUBOIS^CLAIRE",
            patient_age="077Y",
            patient_sex="F",
            rescale_intercept=-1024.0,
            window_center=40.0,
            window_width=80.0,
        )
        files.append((f"ct_sdh_slice_{k + 1:03d}.dcm", dcm_bytes))

    meta = {
        "clinical_label": "CT — Hématome sous-dural aigu droit en croissant (Démo)",
        "glasgow_coma_scale": 13,
        "patient_age_years": 77,
        "patient_sex": "F",
    }
    return files, meta


def generate_mri_swi_iph_series() -> tuple[list[tuple[str, bytes]], dict]:
    """Cas démo 3 : IRM Cérébrale SWI/T2* — Hémorragie lobaire pariéto-occipitale droite (IPH)."""
    rng = np.random.default_rng(314)
    num_slices, rows, cols = 24, 256, 256
    pixel_spacing, slice_thickness = 0.85, 5.0
    study_uid, series_uid = generate_uid(), generate_uid()

    files: list[tuple[str, bytes]] = []
    for k in range(num_slices):
        z_norm = (k / (num_slices - 1)) * 2.0 - 1.0
        yy, xx, cy, cx, bx, by, r_scalp, r_skull_outer, r_brain = _brain_geometry(rows, cols, z_norm)

        img = np.zeros((rows, cols), dtype=np.float32)  # Background air = 0
        img[r_scalp <= 1.0] = 360.0  # Scalp fat/soft tissue
        img[r_skull_outer <= 1.0] = 65.0  # Cortical bone = dark on MRI
        img[r_brain <= 1.0] = 520.0  # White matter on T2*/SWI
        img[(r_brain <= 1.0) & (r_brain >= 0.82)] = 575.0  # Gray matter slightly brighter
        img[(r_brain <= 1.0) & (r_brain >= 0.96)] = 710.0  # Peripheral CSF bright

        hem_z = float(np.exp(-((k - 12.5) / 3.3) ** 2))
        shift_px = +3.6 * hem_z  # Right lobar hemorrhage (image left) -> subtle shift toward +X

        if 7 <= k <= 16:
            vent_scale = float(np.exp(-((k - 11.5) / 3.6) ** 2))
            vcx = cx + shift_px
            v1 = (((xx - (vcx - 13.0)) / (8.5 * vent_scale + 2.0)) ** 2 + ((yy - cy) / (26.0 * vent_scale + 4.0)) ** 2) <= 1.0
            v2 = (((xx - (vcx + 13.0)) / (8.5 * vent_scale + 2.0)) ** 2 + ((yy - cy) / (26.0 * vent_scale + 4.0)) ** 2) <= 1.0
            img[(v1 | v2) & (r_brain <= 0.85)] = 740.0  # Bright CSF in ventricles
            falx = (np.abs(xx - vcx) <= 1.1) & (np.abs(yy - cy) <= by * 0.85) & (r_brain <= 0.94)
            img[falx] = 660.0

        # Right parieto-occipital lobar hemorrhage (patient RIGHT = image LEFT, posterior = +Y)
        # On SWI / T2*, acute/subacute hemorrhage shows dramatic dark susceptibility blooming core + bright edema halo
        if 9 <= k <= 16:
            h_scale = float(np.sqrt(max(0.06, 1.0 - ((k - 12.5) / 4.0) ** 2)))
            hx, hy = cx - 34.0, cy + 32.0
            rx_h, ry_h = 18.0 * h_scale, 20.0 * h_scale
            angle = np.arctan2(yy - hy, xx - hx)
            wobble = 1.0 + 0.09 * np.sin(4 * angle + k * 0.5)
            dist_h = np.sqrt(((xx - hx) / max(1.0, rx_h)) ** 2 + ((yy - hy) / max(1.0, ry_h)) ** 2) / wobble

            halo = (dist_h <= 1.32) & (dist_h > 0.96) & (r_brain <= 0.91)
            img[halo] = 665.0  # Perilesional vasogenic edema hyperintensity

            core = (dist_h <= 1.0) & (r_brain <= 0.90)
            # Marked T2*/SWI susceptibility drop (dark blooming core)
            img[core] = 85.0 + 55.0 * (dist_h[core] ** 2)

        # Chronic finding 1: Isolated right parieto-temporal cortical microbleed (CMB, ~5 mm round dark dot)
        if 13 <= k <= 14:
            mx, my = cx - 52.0, cy + 4.0  # Patient RIGHT (image left), parieto-temporal cortex
            r_cmb = np.hypot(xx - mx, yy - my)
            img[(r_cmb <= 3.1) & (r_brain <= 0.93)] = 78.0

        # Chronic finding 2: Left anterior frontal cortical superficial siderosis (cSS, thin dark cortical ribbon)
        if 14 <= k <= 16:
            ang = np.arctan2(yy - cy, xx - cx)
            # Patient LEFT (image right, x > cx), anterior (y < cy) -> angle around -1.15..-0.58 rad
            css_arc = (r_brain >= 0.865) & (r_brain <= 0.925) & (ang >= -1.15) & (ang <= -0.58)
            img[css_arc] = 45.0

        img = gaussian_filter(img, sigma=0.75)
        img = np.clip(img + rng.normal(0.0, 14.0, size=(rows, cols)).astype(np.float32) * (r_scalp <= 1.05), 0.0, 2000.0)

        dcm_bytes = _build_dicom_bytes(
            img,
            modality="MR",
            slice_index=k,
            z_mm=k * slice_thickness,
            pixel_spacing=pixel_spacing,
            slice_thickness=slice_thickness,
            study_uid=study_uid,
            series_uid=series_uid,
            study_description="IRM Cérébrale — Bilan AVC Hémorragique",
            series_description="AX_SWI_T2STAR_HEMO",
            patient_name_raw="BERNARD^SOPHIE",
            patient_age="061Y",
            patient_sex="F",
            rescale_intercept=0.0,
            window_center=420.0,
            window_width=760.0,
        )
        files.append((f"mri_swi_iph_slice_{k + 1:03d}.dcm", dcm_bytes))

    meta = {
        "clinical_label": "IRM SWI/T2* — Hémorragie lobaire pariéto-occipitale droite (Démo)",
        "glasgow_coma_scale": 14,
        "patient_age_years": 61,
        "patient_sex": "F",
    }
    return files, meta


def generate_all_demo_series() -> list[tuple[list[tuple[str, bytes]], dict]]:
    return [
        generate_ct_iph_ivh_series(),
        generate_ct_sdh_series(),
        generate_mri_swi_iph_series(),
    ]
