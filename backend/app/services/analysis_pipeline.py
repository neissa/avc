"""Pipeline d'analyse IA hybride pour les AVC hémorragiques (Scanner CT & IRM).

Fonctionnalités :
1. Extraction intracrânienne (skull stripping adapté CT Hounsfield et IRM multi-séquences)
2. Inférence locale :
   - Modèle PyTorch 2.5D UNet + classifieur multi-label si poids chargés
   - Moteur radiologique quantitatif CT (50-95 HU) & IRM (SWI/T2* susceptibilité, FLAIR/T1/DWI) sinon
3. Classification anatomique des 5 sous-types (IPH, IVH, SAH, SDH, EDH) avec masques 3D labellisés (1..5)
4. Morphométrie 3D : volume exact par voxels (mL), méthode ABC/2 (mL), diamètres A/B/C (mm),
   densité HU (CT) / ratio de signal (IRM), localisation anatomique, déviation de la ligne médiane (MLS mm)
5. Score ICH (Hemphill 0-6) et estimation pronostique de mortalité à 30 jours.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    binary_opening,
    distance_transform_edt,
    find_objects,
    gaussian_filter,
    label as cc_label,
)

from ai_models.hemorrhage_net import CUDA_AVAILABLE, LocalModelRunner, TORCH_AVAILABLE
from app.config import settings


SUBTYPE_META: dict[int, dict[str, str]] = {
    1: {"code": "IPH", "label_fr": "Hémorragie intraparenchymateuse", "color_hex": "#ef4444"},
    2: {"code": "IVH", "label_fr": "Hémorragie intraventriculaire", "color_hex": "#f97316"},
    3: {"code": "SAH", "label_fr": "Hémorragie sous-arachnoïdienne", "color_hex": "#eab308"},
    4: {"code": "SDH", "label_fr": "Hématome sous-dural", "color_hex": "#a855f7"},
    5: {"code": "EDH", "label_fr": "Hématome épidural", "color_hex": "#06b6d4"},
}

CHRONIC_META: dict[int, dict[str, str]] = {
    6: {"code": "CMB", "label_fr": "Microsaignement cérébral (Microbleed)", "category": "microbleed", "color_hex": "#ec4899"},
    7: {"code": "CSS", "label_fr": "Hémosidérose corticale superficielle", "category": "siderosis", "color_hex": "#14b8a6"},
    8: {"code": "CHRONIC_SCAR", "label_fr": "Séquelle d'hématome ancien / Hémosidérine", "category": "chronic_hematoma", "color_hex": "#6366f1"},
    9: {"code": "WMH", "label_fr": "Leucopathie vasculaire (Microangiopathie)", "category": "leukopathy", "color_hex": "#38bdf8"},
}

ICH_MORTALITY_BY_SCORE = {
    0: 0.0,
    1: 13.0,
    2: 26.0,
    3: 72.0,
    4: 97.0,
    5: 100.0,
    6: 100.0,
}

_MODEL_RUNNER: LocalModelRunner | None = None


def get_model_runner() -> LocalModelRunner:
    global _MODEL_RUNNER
    if _MODEL_RUNNER is None:
        _MODEL_RUNNER = LocalModelRunner(settings.ai_model_weights)
    return _MODEL_RUNNER


def get_engine_capabilities() -> dict:
    runner = get_model_runner()
    return {
        "ai_engine_mode": "pytorch_monai" if runner.loaded else "radiological_hybrid",
        "pytorch_available": TORCH_AVAILABLE,
        "cuda_available": CUDA_AVAILABLE,
        "weights_loaded": runner.loaded,
    }


def compute_ich_score(
    *,
    glasgow_coma_scale: int,
    volume_ml: float,
    ivh_present: bool,
    infratentorial: bool,
    patient_age_years: int | None,
    hemorrhage_detected: bool,
) -> dict:
    """Compute Hemphill ICH Score (0..6) and 30-day mortality reference."""
    if not hemorrhage_detected:
        return {
            "gcs_points": 0,
            "volume_points": 0,
            "ivh_points": 0,
            "infratentorial_points": 0,
            "age_points": 0,
            "total_score": 0,
            "estimated_30d_mortality_pct": 0.0,
        }

    if glasgow_coma_scale <= 4:
        gcs_pts = 2
    elif glasgow_coma_scale <= 12:
        gcs_pts = 1
    else:
        gcs_pts = 0

    vol_pts = 1 if volume_ml >= 30.0 else 0
    ivh_pts = 1 if ivh_present else 0
    infra_pts = 1 if infratentorial else 0
    age_pts = 1 if (patient_age_years is not None and patient_age_years >= 80) else 0

    total = min(6, gcs_pts + vol_pts + ivh_pts + infra_pts + age_pts)
    return {
        "gcs_points": gcs_pts,
        "volume_points": vol_pts,
        "ivh_points": ivh_pts,
        "infratentorial_points": infra_pts,
        "age_points": age_pts,
        "total_score": total,
        "estimated_30d_mortality_pct": ICH_MORTALITY_BY_SCORE.get(total, 100.0),
    }


def _extract_brain_mask_ct(
    volume: np.ndarray,
    pixel_spacing_y: float = 0.85,
    pixel_spacing_x: float = 0.85,
    slice_thickness_mm: float = 5.0,
) -> np.ndarray:
    """Extract true 3D intracranial cranial vault on CT (sealing orbital/ethmoid gaps while rejecting neck/sinuses)."""
    z_count, rows, cols = volume.shape
    pixel_area_mm2 = pixel_spacing_y * pixel_spacing_x
    min_cavity_px = max(350, int(round(900.0 / max(0.1, pixel_area_mm2))))  # >= ~9 cm^2

    brain_mask = np.zeros((z_count, rows, cols), dtype=bool)
    for k in range(z_count):
        sl = volume[k]
        bone = sl > 180
        if bone.sum() < 120:
            continue

        # Parenchymal/CSF/blood tissue is strictly separated from scalp/orbits by BOTH cranial bone (>150) & air (<-100)
        soft = (sl > -25) & (sl < 120)
        opened = binary_opening(soft, iterations=4)
        labeled, num = cc_label(opened)
        if num == 0:
            continue

        # Pick the soft-tissue compartment genuinely enclosed by the cranial bone vault (>=30% bony perimeter)
        best_lbl = 0
        best_score = 0.0
        for cid in range(1, num + 1):
            comp = labeled == cid
            area = int(comp.sum())
            if area < min_cavity_px:
                continue
            ring = binary_dilation(comp, iterations=6) & (~binary_dilation(comp, iterations=1))
            bone_enc = float((ring & bone).sum()) / max(1, int(ring.sum()))
            if bone_enc < 0.30:
                continue
            score = area * bone_enc
            if score > best_score:
                best_score = score
                best_lbl = cid

        if best_lbl == 0:
            continue

        cav = binary_fill_holes(labeled == best_lbl)
        # Regrow up to 4px inside soft tissue while staying strictly away from dense bone & sinus air
        cav = binary_dilation(cav, iterations=4) & soft
        cav = binary_fill_holes(cav)
        near_bone = binary_dilation(sl > 220, iterations=2)
        near_air = binary_dilation(sl < -150, iterations=2)
        brain_mask[k] = cav & (~near_bone) & (~near_air)

    # Exclude 3D skull-dome partial volume right beneath the vertex & right above the skull base
    if z_count >= 6 and slice_thickness_mm < 3.5:
        z_pad = max(1, int(round(1.5 / max(0.3, slice_thickness_mm))))
        dense_bone = volume > 320
        near_bone_z = np.zeros_like(dense_bone)
        for shift in range(-z_pad, z_pad + 1):
            if shift == 0:
                continue
            if shift > 0:
                near_bone_z[:-shift] |= dense_bone[shift:]
            else:
                near_bone_z[-shift:] |= dense_bone[:shift]
        brain_mask &= (~near_bone_z)

    # Keep only the largest 3D connected cranial vault (rejects isolated cervical vertebra / jaw rings on TSA scans)
    if brain_mask.any():
        lbl3d, n3d = cc_label(brain_mask)
        if n3d > 1:
            sizes3d = np.bincount(lbl3d.ravel())
            sizes3d[0] = 0
            brain_mask = lbl3d == int(np.argmax(sizes3d))

    return brain_mask


def _extract_brain_mask_mri(
    volume: np.ndarray,
    pixel_spacing_y: float = 0.85,
    pixel_spacing_x: float = 0.85,
) -> np.ndarray:
    """Extract intracranial brain mask on MRI (robust to Rician background noise, dark skull table,
    scalp/eyeballs, and peripheral cortical dark hemorrhages/siderosis)."""
    z_count, rows, cols = volume.shape
    brain_mask = np.zeros((z_count, rows, cols), dtype=bool)
    p99 = float(np.percentile(volume, 99.5)) if volume.size else 0.0
    if p99 < 50.0:
        return brain_mask

    # Exclude low-intensity Rician air background noise before estimating bright parenchyma mode
    fg = volume[volume > p99 * 0.15]
    if fg.size < 500:
        return brain_mask

    p75 = float(np.percentile(fg, 75))
    parenchyma_low = max(80.0, p75 * 0.52)

    pixel_area_mm2 = pixel_spacing_y * pixel_spacing_x
    min_brain_px = max(350, int(round(900.0 / max(0.1, pixel_area_mm2))))
    cy, cx = rows / 2.0, cols / 2.0

    for k in range(z_count):
        sl = volume[k]
        bright = sl >= parenchyma_low
        if bright.sum() < min_brain_px:
            continue

        # Morphological opening severs outer scalp / face / eyeballs across the dark cortical bone ring
        opened = binary_opening(bright, iterations=3)
        labeled, num = cc_label(opened)
        if num == 0:
            continue

        best_lbl = 0
        best_score = -1.0
        for lbl in range(1, num + 1):
            comp = labeled == lbl
            area = int(comp.sum())
            if area < min_brain_px:
                continue
            ys, xs = np.nonzero(comp)
            dist_center = float(np.hypot(ys.mean() - cy, xs.mean() - cx))
            score = area / (1.0 + (dist_center / max(rows, cols)) * 5.0)
            if score > best_score:
                best_score = score
                best_lbl = lbl

        if best_lbl == 0:
            continue

        # Regrow inside bright parenchyma, bridge peripheral cortical dark hematoma/siderosis notches,
        # and fill internal dark susceptibility cores so lesions remain inside brain_mask!
        brain = binary_dilation(labeled == best_lbl, iterations=3) & bright
        brain = binary_closing(brain, iterations=8)
        brain = binary_fill_holes(brain)
        brain = binary_erosion(brain, iterations=1)
        brain_mask[k] = brain

    # Keep only the largest 3D connected brain volume (rejects isolated jaw/neck slices at inferior margin)
    if brain_mask.any():
        l3, n3 = cc_label(brain_mask)
        if n3 > 1:
            s3 = np.bincount(l3.ravel())
            s3[0] = 0
            brain_mask = l3 == int(np.argmax(s3))

    return brain_mask


def _segment_ct_candidates(
    volume: np.ndarray,
    brain_mask: np.ndarray,
    slice_thickness_mm: float = 5.0,
    pixel_spacing_y: float = 0.85,
    pixel_spacing_x: float = 0.85,
) -> np.ndarray:
    """Detect acute/subacute hemorrhagic hyperdensities using masked normalized smoothing & hysteresis HU thresholding."""
    if not brain_mask.any():
        return np.zeros_like(brain_mask)

    # Masked normalized 3D Gaussian smoothing strictly inside brain_mask (zero skull-bone bleed into cortex!)
    sigma_z = 0.8 if (slice_thickness_mm < 2.5 and volume.shape[0] >= 8) else 0.0
    mf = brain_mask.astype(np.float32)
    num_s = gaussian_filter(volume.astype(np.float32) * mf, sigma=(sigma_z, 0.9, 0.9))
    den_s = gaussian_filter(mf, sigma=(sigma_z, 0.9, 0.9))
    vol_smooth = np.where(den_s > 0.15, num_s / np.maximum(den_s, 1e-4), 0.0)

    # Measure patient-specific brain parenchyma baseline HU (handles both non-contrast CT ~29-34 HU
    # and contrast-enhanced CT / TSA where normal parenchyma enhances up to ~48-55 HU)
    parenchyma_vals = vol_smooth[brain_mask & (vol_smooth > 15.0) & (vol_smooth < 75.0)]
    if parenchyma_vals.size > 500:
        b_med = float(np.median(parenchyma_vals))
        b_iqr = float(np.percentile(parenchyma_vals, 75) - np.percentile(parenchyma_vals, 25))
        b_sigma = max(b_iqr / 1.349, 4.0)
        hu_grow = max(55.0, b_med + 3.8 * b_sigma)
        hu_seed = max(60.0, b_med + 4.4 * b_sigma)
    else:
        hu_grow = 55.0
        hu_seed = 60.0

    # Exclude extreme bottom 5% skull-base / foramen-magnum cap (mandible/clivus partial volume)
    valid_z = np.where(brain_mask.any(axis=(1, 2)))[0]
    work_mask = brain_mask.copy()
    if valid_z.size >= 25:
        z_cut = int(valid_z[0] + max(4, round(0.05 * (valid_z[-1] - valid_z[0]))))
        work_mask[:z_cut] = False

    # Hysteresis: grow full hematoma extent (>= hu_grow) ONLY from high-confidence acute blood seeds (>= hu_seed)
    grow = work_mask & (vol_smooth >= hu_grow) & (vol_smooth <= 95.0) & (volume <= 120)
    seed = work_mask & (vol_smooth >= hu_seed) & (vol_smooth <= 95.0) & (volume <= 120)

    cleaned = np.zeros_like(grow)
    for k in range(volume.shape[0]):
        if grow[k].sum() < 6:
            continue
        sl_clean = binary_opening(grow[k], iterations=1)
        sl_clean = binary_closing(sl_clean, iterations=1)
        sl_clean = binary_fill_holes(sl_clean)
        cleaned[k] = sl_clean & work_mask[k]

    # Fast 3D connected component filtering via find_objects
    voxel_vol_ml = (pixel_spacing_y * pixel_spacing_x * slice_thickness_mm) / 1000.0
    brain_total_vox = max(1, int(brain_mask.sum()))
    if cleaned.any():
        lbl3d, _ = cc_label(cleaned)
        objs = find_objects(lbl3d)
        filtered = np.zeros_like(cleaned)
        for cid, slc in enumerate(objs, 1):
            if slc is None:
                continue
            comp = lbl3d[slc] == cid
            cvox = int(comp.sum())
            cvol_ml = cvox * voxel_vol_ml
            if cvol_ml < 0.50 or (cvox / brain_total_vox) > 0.30:
                continue
            # Require a genuine acute-blood seed core inside this component
            if int((comp & seed[slc]).sum()) < 8:
                continue
            s_vals = vol_smooth[slc][comp]
            raw_vals = volume[slc][comp]
            if float(np.percentile(s_vals, 90)) < max(62.0, hu_seed):
                continue
            # Reject dense physiological calcifications (pineal / choroid plexus > 120 HU)
            if float((raw_vals > 120).mean()) > 0.20:
                continue
            filtered[slc] |= comp
        cleaned = filtered

    return cleaned


def _mri_parenchyma_stats(volume: np.ndarray, brain_mask: np.ndarray) -> tuple[float, float]:
    """Robustly estimate normal bright brain parenchyma median and sigma on MRI (excluding dark cavities/CSF)."""
    bvals = volume[brain_mask]
    if bvals.size < 200:
        return 500.0, 50.0
    p90 = float(np.percentile(bvals, 90))
    bright_vals = bvals[bvals >= p90 * 0.45]
    if bright_vals.size < 200:
        bright_vals = bvals
    med = float(np.median(bright_vals))
    iqr = float(np.percentile(bright_vals, 75) - np.percentile(bright_vals, 25))
    sigma = max(iqr / 1.349, 15.0)
    return med, sigma


def _is_contralaterally_asymmetric_dark(
    volume: np.ndarray,
    brain_mask: np.ndarray,
    peak_k: int,
    ys_g: np.ndarray,
    xs_g: np.ndarray,
    med: float,
    pixel_spacing_x: float,
    min_mirror_ratio: float = 0.72,
    min_midline_mm: float = 5.0,
) -> bool:
    """Reject midline venous sinuses/falx and bilateral symmetric basal ganglia/petrous artifacts on SWI/T2*."""
    cols = volume.shape[2]
    _, bm_xs = np.nonzero(brain_mask[peak_k])
    if bm_xs.size < 50:
        return True
    mid_x = float(bm_xs.mean())
    if abs(float(xs_g.mean()) - mid_x) * pixel_spacing_x < min_midline_mm:
        return False
    mx = np.clip(np.rint(2.0 * mid_x - xs_g).astype(int), 0, cols - 1)
    my = np.clip(ys_g, 0, volume.shape[1] - 1)
    mirror_ratio = float(np.median(volume[peak_k, my, mx]) / max(1.0, med))
    return mirror_ratio >= min_mirror_ratio


def _segment_mri_candidates(
    volume: np.ndarray,
    brain_mask: np.ndarray,
    mri_sequence: str | None,
    pixel_spacing_y: float = 0.85,
    pixel_spacing_x: float = 0.85,
    slice_thickness_mm: float = 5.0,
) -> np.ndarray:
    """Detect acute hemorrhagic lesions on MRI based on sequence physics (SWI/SWAN/T2* vs FLAIR/T1/DWI)."""
    seq = (mri_sequence or "OTHER").upper()
    if not brain_mask.any():
        return np.zeros_like(brain_mask)

    med, sigma = _mri_parenchyma_stats(volume, brain_mask)
    valid_z = np.where(brain_mask.any(axis=(1, 2)))[0]
    if valid_z.size == 0:
        return np.zeros_like(brain_mask)
    z0, z1 = int(valid_z[0]), int(valid_z[-1])
    z_span = max(1, z1 - z0)
    z_count = volume.shape[0]
    voxel_vol_ml = (pixel_spacing_y * pixel_spacing_x * slice_thickness_mm) / 1000.0

    # --- SWI / SWAN / T2*: Hysteresis dark susceptibility + hole filling + contralateral asymmetry ---
    if seq in ("SWI", "T2*"):
        inner = np.zeros_like(brain_mask)
        for k in range(z0, z1 + 1):
            if brain_mask[k].sum() < 400:
                continue
            z_rel = (k - z0) / z_span
            # Skip skull-base petrous/mastoid air-susceptibility slices & extreme vertex cap on 3D SWAN/SWI
            if z_span >= 20 and (z_rel < 0.28 or k >= z1 - 1):
                continue
            inner[k] = binary_erosion(brain_mask[k], iterations=1)

        grow = inner & (volume <= med * 0.48) & (volume > 1)
        seed = inner & (volume <= med * 0.22) & (volume > 1)

        # Close ring-shaped acute deoxyhemoglobin blooming halos into solid hematomas
        solid = np.zeros_like(grow)
        for k in range(z_count):
            if grow[k].sum() >= 6:
                g2 = binary_closing(grow[k], iterations=2)
                g2 = binary_fill_holes(g2)
                solid[k] = g2 & inner[k]
        # 3D closing bridges slight inter-slice shifts of oblique cortical hematomas on thin-slice SWAN/SWI
        if z_count >= 12 and slice_thickness_mm < 4.0 and solid.any():
            solid = binary_closing(solid, structure=np.ones((3, 9, 9), dtype=bool)) & inner

        cleaned = np.zeros_like(solid)
        if solid.any():
            lbl3d, _ = cc_label(solid)
            objs = find_objects(lbl3d)
            for cid, slc in enumerate(objs, 1):
                if slc is None:
                    continue
                comp = lbl3d[slc] == cid
                cvox = int(comp.sum())
                cvol_ml = cvox * voxel_vol_ml
                if cvox < 20 or cvol_ml < 0.20:
                    continue
                if int((comp & seed[slc]).sum()) < 4:
                    continue
                # Require strong genuine deoxyhemoglobin susceptibility drop (rejects mild artifact shading > 0.35)
                if float(volume[slc][comp].mean() / max(1.0, med)) > 0.35:
                    continue
                per_z = comp.sum(axis=(1, 2))
                pk_rel = int(np.argmax(per_z))
                pk = pk_rel + slc[0].start
                pys, pxs = np.nonzero(comp[pk_rel])
                ys_g = pys + slc[1].start
                xs_g = pxs + slc[2].start
                if not _is_contralaterally_asymmetric_dark(
                    volume, brain_mask, pk, ys_g, xs_g, med, pixel_spacing_x
                ):
                    continue
                cleaned[slc] |= comp
        return cleaned

    # --- FLAIR / T1 / DWI / OTHER ---
    cleaned = np.zeros_like(brain_mask)
    for k in range(z0, z1 + 1):
        bm = brain_mask[k]
        if bm.sum() < 400:
            continue
        inner_bm = binary_erosion(bm, iterations=2)
        sl = volume[k]

        if seq == "FLAIR":
            # Acute hematoma on FLAIR: focal dark deoxyhemoglobin core bordered by bright vasogenic edema halo
            dark_core = inner_bm & (sl <= med * 0.50) & (sl > 5)
            bright_halo = inner_bm & (sl >= max(med * 1.45, med + 2.2 * sigma))
            near_halo = binary_dilation(bright_halo, iterations=3)
            cand = dark_core & near_halo
        elif seq in ("T1", "DWI"):
            thresh_bright = med + 2.8 * sigma
            cand = inner_bm & (sl >= thresh_bright)
        else:
            cand = inner_bm & (((sl <= med * 0.35) & (sl > 5)) | (sl >= med + 3.2 * sigma))

        if cand.sum() < 12:
            continue
        cand = binary_opening(cand, iterations=1)
        cand = binary_closing(cand, iterations=1)
        cand = binary_fill_holes(cand)
        cleaned[k] = cand & bm

    return cleaned


def _classify_components_to_subtypes(
    volume: np.ndarray,
    brain_mask: np.ndarray,
    cand_mask: np.ndarray,
    modality: str,
    pixel_spacing_y: float,
    pixel_spacing_x: float,
    slice_thickness_mm: float,
) -> tuple[np.ndarray, dict[int, float]]:
    """Assign each 3D hemorrhage component to a subtype (1=IPH, 2=IVH, 3=SAH, 4=SDH, 5=EDH)
    and compute subtype probabilities."""
    z_count, rows, cols = volume.shape
    voxel_vol_ml = (pixel_spacing_y * pixel_spacing_x * slice_thickness_mm) / 1000.0
    label_mask = np.zeros((z_count, rows, cols), dtype=np.uint8)

    # Precompute per-slice distance from inner table (boundary of brain_mask) in mm
    dist_inner_mm = np.zeros((z_count, rows, cols), dtype=np.float32)
    brain_center_x = np.full(z_count, cols / 2.0, dtype=np.float32)
    brain_center_y = np.full(z_count, rows / 2.0, dtype=np.float32)
    brain_rx = np.full(z_count, cols * 0.30, dtype=np.float32)
    brain_ry = np.full(z_count, rows * 0.35, dtype=np.float32)

    for k in range(z_count):
        bm = brain_mask[k]
        if bm.sum() < 200:
            continue
        dist_inner_mm[k] = distance_transform_edt(bm, sampling=(pixel_spacing_y, pixel_spacing_x))
        ys, xs = np.nonzero(bm)
        brain_center_y[k] = float(ys.mean())
        brain_center_x[k] = float(xs.mean())
        brain_ry[k] = max(20.0, float((ys.max() - ys.min()) / 2.0))
        brain_rx[k] = max(20.0, float((xs.max() - xs.min()) / 2.0))

    # Central ventricular reference mask (adjacent to CSF ventricles in mid-brain slices)
    vent_zone = np.zeros_like(brain_mask)
    yy, xx = np.mgrid[0:rows, 0:cols]
    for k in range(z_count):
        z_rel = k / max(1, z_count - 1)
        if 0.25 <= z_rel <= 0.72 and brain_mask[k].sum() > 400:
            cx, cy = brain_center_x[k], brain_center_y[k]
            rx, ry = brain_rx[k], brain_ry[k]
            central_ellipse = (((xx - cx) / (0.34 * rx)) ** 2 + ((yy - cy) / (0.48 * ry)) ** 2) <= 1.0
            if modality == "CT":
                csf = brain_mask[k] & (volume[k] >= -5) & (volume[k] <= 19) & central_ellipse
            else:
                bvals = volume[k][brain_mask[k]]
                p85 = float(np.percentile(bvals, 85)) if bvals.size > 50 else 650.0
                csf = brain_mask[k] & (volume[k] >= p85) & central_ellipse
            if csf.sum() > 25:
                vent_zone[k] = binary_dilation(csf, iterations=4) & central_ellipse
            else:
                vent_zone[k] = central_ellipse & (dist_inner_mm[k] > 18.0)

    labeled_3d, num_comp = cc_label(cand_mask)
    subtype_scores: dict[int, float] = {1: 0.03, 2: 0.02, 3: 0.02, 4: 0.02, 5: 0.02}

    # Filter tiny noise components (< 0.20 mL or < 20 voxels)
    for comp_id in range(1, num_comp + 1):
        comp = labeled_3d == comp_id
        vox_count = int(comp.sum())
        vol_ml = vox_count * voxel_vol_ml
        if vox_count < 20 or vol_ml < 0.20:
            continue

        # Check if this component spans both intraparenchymal and ventricular compartments (IPH + IVH)
        vent_overlap = comp & vent_zone
        non_vent = comp & (~vent_zone)
        vent_frac = float(vent_overlap.sum()) / max(1, vox_count)

        # Compute distance to inner table
        dists = dist_inner_mm[comp]
        min_d = float(np.percentile(dists, 5))
        mean_d = float(dists.mean())
        max_d = float(np.percentile(dists, 95))

        # Estimate 2D shape on the component's peak slice (elongation & crescenticity)
        slice_counts = comp.sum(axis=(1, 2))
        peak_k = int(np.argmax(slice_counts))
        peak_2d = comp[peak_k]
        ys, xs = np.nonzero(peak_2d)
        h_mm = float((ys.max() - ys.min() + 1) * pixel_spacing_y)
        w_mm = float((xs.max() - xs.min() + 1) * pixel_spacing_x)
        aspect = max(h_mm, w_mm) / max(1.0, min(h_mm, w_mm))
        bbox_fill = float(peak_2d.sum()) / max(1.0, float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)))
        mean_thickness_mm = 2.0 * float(distance_transform_edt(peak_2d, sampling=(pixel_spacing_y, pixel_spacing_x)).max())

        # Case A: Pure ventricular clot (IVH)
        if vent_frac >= 0.55 and mean_d > 14.0:
            label_mask[comp] = 2
            subtype_scores[2] = max(subtype_scores[2], min(0.96, 0.72 + 0.24 * vent_frac))
            continue

        # On MRI SWI/T2*, thin superficial dark ribbons along the cortex (rotation-invariant thickness <= 6.5 mm
        # & elongated arc length / thickness >= 2.2) are Cortical Superficial Siderosis (cSS — chronic), NOT acute IPH/SDH!
        area_2d_mm2 = float(peak_2d.sum()) * pixel_spacing_x * pixel_spacing_y
        ribbon_ratio = area_2d_mm2 / max(1.0, mean_thickness_mm ** 2)
        if modality == "MR" and min_d <= 8.0 and mean_d <= 12.0 and mean_thickness_mm <= 6.5 and (aspect >= 2.0 or ribbon_ratio >= 2.0):
            continue

        # Case B: Extra-axial collection hugging the inner cranial table (SDH vs EDH vs SAH)
        # Note: compact small focal cortical/subcortical hematomas (< 4 mL & < 32 mm span, e.g. lobar occipital IPH)
        # sit near the inner table too — require a genuine extra-axial span/volume before calling SDH/EDH!
        max_span_mm = max(h_mm, w_mm)
        if min_d <= 3.5 and mean_d <= 10.5 and max_d <= 22.0 and (vol_ml >= 3.0 or max_span_mm >= 32.0):
            if mean_thickness_mm <= 4.5 and aspect >= 3.2:
                # Very thin linear peripheral blood -> SAH
                label_mask[comp] = 3
                subtype_scores[3] = max(subtype_scores[3], 0.84)
            elif aspect >= 2.1 or bbox_fill < 0.52:
                # Crescent-shaped extra-axial along hemispheric convexity -> SDH
                label_mask[comp] = 4
                subtype_scores[4] = max(subtype_scores[4], min(0.97, 0.78 + 0.06 * min(aspect, 3.0)))
                subtype_scores[5] = max(subtype_scores[5], 0.14)
            else:
                # Compact biconvex lentiform extra-axial -> EDH
                label_mask[comp] = 5
                subtype_scores[5] = max(subtype_scores[5], min(0.95, 0.76 + 0.25 * bbox_fill))
                subtype_scores[4] = max(subtype_scores[4], 0.18)
            continue

        # Case C: Intraparenchymal hemorrhage (IPH), possibly with intraventricular extension (IVH)
        if vent_overlap.sum() >= 18 and (vent_overlap.sum() * voxel_vol_ml) >= 0.25 and non_vent.sum() >= 30:
            label_mask[non_vent] = 1
            label_mask[vent_overlap] = 2
            subtype_scores[1] = max(subtype_scores[1], min(0.98, 0.82 + 0.008 * min(vol_ml, 20.0)))
            subtype_scores[2] = max(subtype_scores[2], min(0.93, 0.72 + 0.35 * vent_frac))
        else:
            label_mask[comp] = 1
            subtype_scores[1] = max(subtype_scores[1], min(0.98, 0.80 + 0.009 * min(vol_ml, 20.0)))

    return label_mask, subtype_scores


def _estimate_midline_shift(
    volume: np.ndarray,
    brain_mask: np.ndarray,
    label_mask: np.ndarray,
    modality: str,
    pixel_spacing_x: float,
) -> tuple[float, str, dict[str, dict]]:
    """Estimate midline shift (MLS in mm) on mid-ventricular axial slices and build viewer overlay data."""
    z_count, rows, cols = volume.shape
    overlays: dict[str, dict] = {}
    slice_shifts_px: list[float] = []

    # Restrict MLS search strictly to mid-ventricular slices of the ACTUAL intracranial cavity
    brain_z = np.where(brain_mask.sum(axis=(1, 2)) >= 400)[0]
    if brain_z.size == 0:
        return 0.0, "none", {}
    bz_min, bz_max = int(brain_z[0]), int(brain_z[-1])
    bz_span = bz_max - bz_min
    if bz_span <= 2:
        z_lo, z_hi = bz_min, bz_max
    else:
        z_lo = bz_min + int(bz_span * 0.35)
        z_hi = bz_min + int(bz_span * 0.68)

    # Determine hemisphere mass-effect direction prior from hemorrhage center of mass
    hem_voxels = label_mask > 0
    hem_bias_sign = 0.0  # expected shift direction in image X (+1 if lesion on image-left pushes midline right)
    if hem_voxels.any():
        _, _, hxs = np.nonzero(hem_voxels)
        _, _, bxs = np.nonzero(brain_mask)
        if bxs.size > 0:
            delta = float(hxs.mean() - bxs.mean())
            if abs(delta) > 4.0:
                hem_bias_sign = -1.0 if delta > 0 else 1.0  # lesion on image right (+X) pushes midline left (-X)

    for k in range(z_lo, z_hi + 1):
        bm = brain_mask[k]
        if bm.sum() < 1000:
            continue
        ys, xs = np.nonzero(bm)
        y_top = float(ys.min())
        y_bottom = float(ys.max())
        ideal_x = float(xs.mean())

        # Restrict vertical band to ventricular/septum zone
        y_band_lo = int(y_top + 0.28 * (y_bottom - y_top))
        y_band_hi = int(y_top + 0.72 * (y_bottom - y_top))
        x_band_lo = max(0, int(ideal_x - 22))
        x_band_hi = min(cols, int(ideal_x + 23))

        band_bm = bm[y_band_lo:y_band_hi, x_band_lo:x_band_hi]
        band_sl = volume[k, y_band_lo:y_band_hi, x_band_lo:x_band_hi]
        if band_bm.sum() < 100:
            continue

        # Locate ventricles (CSF) in the central band to track the septum pellucidum centroid
        if modality == "CT":
            csf = band_bm & (band_sl >= -5) & (band_sl <= 16)
        else:
            bvals = volume[k][bm]
            p88 = float(np.percentile(bvals, 88)) if bvals.size > 100 else 680.0
            csf = band_bm & (band_sl >= p88)

        shifted_x = ideal_x
        if csf.sum() >= 45:
            # Include IVH voxels as part of the ventricular system so blood-filled ventricle doesn't fake a shift
            ivh_band = (label_mask[k, y_band_lo:y_band_hi, x_band_lo:x_band_hi] == 2)
            vent_full = csf | ivh_band
            _, vxs = np.nonzero(vent_full)
            cand_x = float(x_band_lo + vxs.mean())
            raw_shift = cand_x - ideal_x
            # Reject spurious shifts larger than 20 mm or opposite to a large unilateral mass effect
            if abs(raw_shift * pixel_spacing_x) <= 20.0:
                if hem_bias_sign == 0.0 or (raw_shift * hem_bias_sign >= -1.5):
                    shifted_x = cand_x

        shift_px = shifted_x - ideal_x
        shift_mm = abs(shift_px) * pixel_spacing_x
        slice_shifts_px.append(shift_px)
        overlays[str(k)] = {
            "ideal_x": round(ideal_x, 2),
            "shifted_x": round(shifted_x, 2),
            "y_top": round(y_top, 1),
            "y_bottom": round(y_bottom, 1),
            "shift_mm": round(float(shift_mm), 2),
        }

    if not slice_shifts_px:
        return 0.0, "none", {}

    # Robust estimate: 75th-percentile magnitude when hemorrhage is present, median otherwise to reject single-slice noise
    arr = np.array(slice_shifts_px, dtype=np.float32)
    if hem_voxels.any():
        idx_max = int(np.argmax(np.abs(arr)))
        neighbors = arr[max(0, idx_max - 1): min(len(arr), idx_max + 2)]
        signed_px = float(np.median(neighbors))
    else:
        signed_px = float(np.median(arr))
    mls_mm = round(abs(signed_px) * pixel_spacing_x, 2)

    if mls_mm < 1.5:
        return 0.0, "none", overlays

    # Radiological convention: image -X = patient RIGHT, image +X = patient LEFT
    direction = "left_to_right" if signed_px < 0 else "right_to_left"
    return mls_mm, direction, overlays


def _localize_lesion(
    label_mask: np.ndarray,
    brain_mask: np.ndarray,
    primary_subtype: str,
) -> tuple[str, str, bool]:
    """Infer anatomical hemisphere, descriptive French region, and infratentorial flag."""
    hem = label_mask > 0
    if not hem.any():
        return "none", "Aucune hémorragie intracrânienne détectée", False

    zs, ys, xs = np.nonzero(hem)
    bzs, bys, bxs = np.nonzero(brain_mask)
    if bxs.size == 0:
        return "none", "Région intracrânienne", False

    cx = float(bxs.mean())
    cy = float(bys.mean())
    z_min, z_max = float(bzs.min()), float(bzs.max())
    z_rel = (float(zs.mean()) - z_min) / max(1.0, z_max - z_min)

    # Radiological axial convention: image RIGHT (x > cx) = patient LEFT
    left_patient_frac = float((xs > cx + 3.0).mean())
    right_patient_frac = float((xs < cx - 3.0).mean())
    if left_patient_frac > 0.65:
        hemisphere = "left"
        hemi_fr = "gauche"
    elif right_patient_frac > 0.65:
        hemisphere = "right"
        hemi_fr = "droit" if primary_subtype in ("SDH", "EDH") else "droite"
    elif left_patient_frac > 0.25 and right_patient_frac > 0.25:
        hemisphere = "bilateral"
        hemi_fr = "bilatérale"
    else:
        hemisphere = "midline"
        hemi_fr = "médiane"

    infratentorial = z_rel < 0.27

    # Anterior / central / posterior along Y (in axial DICOM, small Y = anterior/frontal, large Y = posterior/occipital)
    y_norm = (float(ys.mean()) - cy) / max(1.0, (float(bys.max() - bys.min()) / 2.0))
    x_norm = abs(float(xs.mean()) - cx) / max(1.0, (float(bxs.max() - bxs.min()) / 2.0))

    if infratentorial:
        region = f"Fosse postérieure / Cérébelleuse {hemi_fr}"
    elif primary_subtype == "SDH":
        region = f"Espace sous-dural hémisphérique {hemi_fr}"
    elif primary_subtype == "EDH":
        region = f"Espace épidural temporo-pariétal {hemi_fr}"
    elif primary_subtype == "SAH":
        region = f"Espaces sous-arachnoïdiens ({hemi_fr})"
    elif primary_subtype == "IVH":
        region = f"Système ventriculaire ({hemi_fr})"
    else:
        # IPH: deep vs lobar
        if x_norm < 0.50 and abs(y_norm) < 0.30:
            region = f"Profonde capsulo-lenticulaire / noyau gris {hemi_fr}"
        elif y_norm < -0.25:
            region = f"Lobaire frontale {hemi_fr}"
        elif y_norm > 0.25:
            region = f"Lobaire pariéto-occipitale {hemi_fr}"
        else:
            region = f"Lobaire temporo-pariétale {hemi_fr}"

    return hemisphere, region, infratentorial


def _compute_fazekas_score(
    *,
    volume: np.ndarray,
    brain_mask: np.ndarray,
    wmh_clean: np.ndarray,
    seq: str,
    med: float,
    pixel_spacing_y: float,
    pixel_spacing_x: float,
    slice_thickness_mm: float,
) -> dict:
    """Compute clinical two-compartment Fazekas score (Fazekas et al., AJR 1987) on FLAIR/T2 MRI:
    - PVWMH (0-3): Periventricular white matter hyperintensities (<= 10 mm from lateral ventricles)
    - DWMH  (0-3): Deep / subcortical white matter hyperintensities (> 10 mm from lateral ventricles)
    - Global grade (0-3): max(PVWMH, DWMH); Total score (0-6): PVWMH + DWMH.
    """
    z_count, rows, cols = volume.shape
    voxel_vol_ml = (pixel_spacing_y * pixel_spacing_x * slice_thickness_mm) / 1000.0
    total_vox = int(wmh_clean.sum())
    total_vol = round(total_vox * voxel_vol_ml, 2)

    if total_vol < 0.20:
        return {
            "available": True,
            "pvwmh_grade": 0,
            "dwmh_grade": 0,
            "global_grade": 0,
            "total_score": 0,
            "pvwmh_volume_ml": 0.0,
            "dwmh_volume_ml": 0.0,
            "total_wmh_volume_ml": total_vol,
            "dominant_compartment": "aucun",
            "interpretation_fr": "Fazekas 0/3 : absence d'hypersignal significatif de la substance blanche.",
        }

    # Build ventricular reference mask per slice (dark CSF on FLAIR, bright CSF on T2, inside central brain ellipse)
    yy, xx = np.mgrid[0:rows, 0:cols]
    dist_vent_mm = np.full((z_count, rows, cols), 99.0, dtype=np.float32)

    for k in range(z_count):
        bm = brain_mask[k]
        if bm.sum() < 400:
            continue
        ys, xs = np.nonzero(bm)
        cy, cx = float(ys.mean()), float(xs.mean())
        ry = max(18.0, float((ys.max() - ys.min()) / 2.0))
        rx = max(18.0, float((xs.max() - xs.min()) / 2.0))
        central = (((xx - cx) / (0.42 * rx)) ** 2 + ((yy - cy) / (0.52 * ry)) ** 2) <= 1.0

        if seq == "FLAIR":
            vent = bm & central & (volume[k] <= med * 0.42) & (volume[k] > 1)
        else:
            bvals = volume[k][bm]
            p90 = float(np.percentile(bvals, 90)) if bvals.size > 50 else med * 1.4
            vent = bm & central & (volume[k] >= p90)

        if vent.sum() >= 15:
            dist_vent_mm[k] = distance_transform_edt(~vent, sampling=(pixel_spacing_y, pixel_spacing_x))
        else:
            # Fallback to central ventricular ellipse boundary on slices above/below body of ventricles
            dist_vent_mm[k] = distance_transform_edt(~(bm & central), sampling=(pixel_spacing_y, pixel_spacing_x))

    # Split WMH into Periventricular (<= 10 mm from ventricles) vs Deep (> 10 mm)
    pv_mask = wmh_clean & (dist_vent_mm <= 10.0)
    dw_mask = wmh_clean & (dist_vent_mm > 10.0)

    pv_vol = round(int(pv_mask.sum()) * voxel_vol_ml, 2)
    dw_vol = round(int(dw_mask.sum()) * voxel_vol_ml, 2)

    # Measure radial thickness of periventricular WMH (max distance from ventricles reached by continuous PV WMH)
    pv_max_thick_mm = 0.0
    if pv_mask.any():
        # Include confluent extensions connected to PVWMH up to 18mm
        pv_connected = wmh_clean & (dist_vent_mm <= 18.0)
        pv_max_thick_mm = float(np.percentile(dist_vent_mm[pv_connected], 95)) if pv_connected.any() else 0.0

    # Grade PVWMH (0-3)
    if pv_vol < 0.25:
        pv_grade = 0
    elif pv_vol < 2.0 and pv_max_thick_mm < 5.0:
        pv_grade = 1  # Caps / pencil-thin lining
    elif pv_vol < 6.5 and pv_max_thick_mm < 10.0:
        pv_grade = 2  # Smooth halo
    else:
        pv_grade = 3  # Irregular confluent periventricular WMH extending into deep white matter

    # Measure largest deep white matter focus diameter (mm)
    dw_max_diam_mm = 0.0
    if dw_mask.any():
        dlbl, _ = cc_label(dw_mask)
        for cid, slc in enumerate(find_objects(dlbl), 1):
            if slc is None:
                continue
            comp = dlbl[slc] == cid
            if int(comp.sum()) < 4:
                continue
            per_z = comp.sum(axis=(1, 2))
            pk_rel = int(np.argmax(per_z))
            pys, pxs = np.nonzero(comp[pk_rel])
            diam = float(np.hypot((pxs.max() - pxs.min() + 1) * pixel_spacing_x, (pys.max() - pys.min() + 1) * pixel_spacing_y))
            if diam > dw_max_diam_mm:
                dw_max_diam_mm = diam

    # Grade DWMH (0-3)
    if dw_vol < 0.15:
        dw_grade = 0
    elif dw_vol < 1.5 and dw_max_diam_mm < 6.0:
        dw_grade = 1  # Punctate foci
    elif dw_vol < 6.0 and dw_max_diam_mm < 14.0:
        dw_grade = 2  # Beginning confluence
    else:
        dw_grade = 3  # Large confluent areas

    global_grade = max(pv_grade, dw_grade)
    total_score = pv_grade + dw_grade

    if pv_vol >= 1.35 * max(0.1, dw_vol):
        dominant = "périventriculaire"
    elif dw_vol >= 1.35 * max(0.1, pv_vol):
        dominant = "profond"
    else:
        dominant = "mixte (périventriculaire et profond)"

    grade_desc = {
        0: "Absence de leucopathie significative",
        1: "Leucopathie légère (foyers ponctiformes / fin liseré périventriculaire)",
        2: "Leucopathie modérée (halo périventriculaire / début de confluence)",
        3: "Leucopathie sévère confluente (microangiopathie vasculaire étendue)",
    }
    interp = (
        f"Fazekas {global_grade}/3 (PVWMH {pv_grade}/3, DWMH {dw_grade}/3 — total {total_score}/6) : "
        f"{grade_desc[global_grade]}, à prédominance {dominant} (volume WMH total {total_vol:.1f} mL)."
    )

    return {
        "available": True,
        "pvwmh_grade": pv_grade,
        "dwmh_grade": dw_grade,
        "global_grade": global_grade,
        "total_score": total_score,
        "pvwmh_volume_ml": pv_vol,
        "dwmh_volume_ml": dw_vol,
        "total_wmh_volume_ml": total_vol,
        "dominant_compartment": dominant,
        "interpretation_fr": interp,
    }


def _detect_mri_chronic_findings(
    *,
    volume: np.ndarray,
    brain_mask: np.ndarray,
    acute_label_mask: np.ndarray,
    mri_sequence: str | None,
    pixel_spacing_y: float,
    pixel_spacing_x: float,
    slice_thickness_mm: float,
    ds_factor: int,
) -> tuple[np.ndarray, list[dict], dict | None]:
    """Detect chronic / old hemorrhagic events and microangiopathy markers on MRI:
    - SWI / T2*: Cerebral Microbleeds (CMB, 2-10 mm round hemosiderin dots),
      Cortical Superficial Siderosis (cSS, thin curvilinear cortical hemosiderin ribbons),
      and Chronic Hemosiderin Scars (larger non-edematous old hemorrhage remnants).
    - FLAIR / T2: Chronic encephalomalacic/hemosiderin cavities & Vascular Leukopathy (WMH / Fazekas).
    """
    z_count, rows, cols = volume.shape
    chronic_mask = np.zeros((z_count, rows, cols), dtype=np.uint8)
    findings: list[dict] = []
    fazekas_score: dict | None = None

    if not brain_mask.any():
        return chronic_mask, findings, fazekas_score

    seq = (mri_sequence or "OTHER").upper()
    acute_union = acute_label_mask > 0
    # Exclude immediate margin around acute hematomas so acute borders aren't double-counted as CMB/cSS
    acute_buffer = np.zeros_like(acute_union)
    for k in range(z_count):
        if acute_union[k].any():
            acute_buffer[k] = binary_dilation(acute_union[k], iterations=2)

    med, sigma = _mri_parenchyma_stats(volume, brain_mask & (~acute_union))
    voxel_vol_ml = (pixel_spacing_y * pixel_spacing_x * slice_thickness_mm) / 1000.0
    valid_z = np.where(brain_mask.any(axis=(1, 2)))[0]
    z0, z1 = (int(valid_z[0]), int(valid_z[-1])) if valid_z.size else (0, z_count - 1)
    z_span = max(1, z1 - z0)

    # Precompute brain geometry & distance to cortical/inner surface
    dist_inner_mm = np.zeros((z_count, rows, cols), dtype=np.float32)
    bzs, bys, bxs = np.nonzero(brain_mask)
    cx_all, cy_all = float(bxs.mean()), float(bys.mean())
    ry_all = max(20.0, float((bys.max() - bys.min()) / 2.0))
    rx_all = max(20.0, float((bxs.max() - bxs.min()) / 2.0))
    z_min_b, z_max_b = float(bzs.min()), float(bzs.max())

    for k in range(z_count):
        if brain_mask[k].sum() >= 200:
            dist_inner_mm[k] = distance_transform_edt(brain_mask[k], sampling=(pixel_spacing_y, pixel_spacing_x))

    def _describe_location(ys: np.ndarray, xs: np.ndarray, zs: np.ndarray, mean_d_mm: float, cat: str) -> str:
        x_mean, y_mean, z_mean = float(xs.mean()), float(ys.mean()), float(zs.mean())
        # Radiological convention: image RIGHT (x > cx) = patient LEFT
        if x_mean > cx_all + 3.0:
            hemi = "gauche"
        elif x_mean < cx_all - 3.0:
            hemi = "droite" if cat != "microbleed" else "droit"
        else:
            hemi = "médian(e)"
        z_rel = (z_mean - z_min_b) / max(1.0, z_max_b - z_min_b)
        y_norm = (y_mean - cy_all) / ry_all
        x_norm = abs(x_mean - cx_all) / rx_all

        if z_rel < 0.25:
            return f"Fosse postérieure / Cérébelleux {hemi}"
        if cat == "siderosis":
            if y_norm < -0.22:
                return f"Corticale frontale antérieure {hemi}"
            if y_norm > 0.22:
                return f"Corticale pariéto-occipitale {hemi}"
            return f"Corticale pariéto-temporale {hemi}"
        if cat == "microbleed":
            depth = "Cortical / Lobaire" if mean_d_mm <= 15.0 else "Profond"
            if y_norm < -0.25:
                lobe = "frontal"
            elif y_norm > 0.30:
                lobe = "occipital"
            elif x_norm > 0.45:
                lobe = "pariéto-temporal"
            else:
                lobe = "noyau gris" if mean_d_mm > 15.0 else "pariétal"
            return f"{depth} {lobe} {hemi}"
        if y_norm < -0.22:
            return f"Frontale {hemi}"
        if y_norm > 0.22:
            return f"Pariéto-occipitale {hemi}"
        return f"Temporo-pariétale {hemi}"

    # --- PATH A: Susceptibility sequences (SWI / SWAN / T2* / OTHER) -> CMB, cSS, Chronic Hemosiderin Scars ---
    if seq in ("SWI", "T2*", "OTHER"):
        # Use strictly positive susceptibility thresholds (never negative on high-IQR real MRI!)
        thresh_dark = max(med * 0.18, min(med * 0.44, med - 2.6 * sigma))
        seed_dark = med * 0.25
        inner_bm = np.zeros_like(brain_mask)
        for k in range(z0, z1 + 1):
            if brain_mask[k].sum() < 400:
                continue
            z_rel = (k - z0) / z_span
            if z_span >= 20 and (z_rel < 0.22 or k >= z1 - 1):
                continue
            inner_bm[k] = binary_erosion(brain_mask[k], iterations=1)

        dark_cand = inner_bm & (~acute_buffer) & (volume <= thresh_dark) & (volume > 1)
        if dark_cand.any():
            lbl3d, _ = cc_label(dark_cand)
            objs = find_objects(lbl3d)
            for cid, slc in enumerate(objs, 1):
                if slc is None:
                    continue
                comp = lbl3d[slc] == cid
                cvox = int(comp.sum())
                if cvox < 4:
                    continue
                # Require genuine susceptibility drop core (<= 0.25 * med)
                if float(volume[slc][comp].min()) > seed_dark:
                    continue
                cvol_ml = round(cvox * voxel_vol_ml, 3)

                per_z = comp.sum(axis=(1, 2))
                nz = np.where(per_z > 0)[0]
                pk_rel = int(np.argmax(per_z))
                pk = pk_rel + slc[0].start
                z_start = int(nz[0]) + slc[0].start
                z_end = int(nz[-1]) + slc[0].start
                z_span_mm = float((z_end - z_start + 1) * slice_thickness_mm)

                peak_2d = comp[pk_rel]
                pys, pxs = np.nonzero(peak_2d)
                ys_pk_g = pys + slc[1].start
                xs_pk_g = pxs + slc[2].start

                # Reject midline sinuses/falx & bilateral symmetric basal ganglia / choroid plexus
                if not _is_contralaterally_asymmetric_dark(
                    volume, brain_mask, pk, ys_pk_g, xs_pk_g, med, pixel_spacing_x
                ):
                    continue
                # Principal-axis length & thickness in mm
                pts_mm = np.column_stack([pxs * pixel_spacing_x, pys * pixel_spacing_y])
                if len(pts_mm) >= 3:
                    centered = pts_mm - pts_mm.mean(axis=0)
                    _, _, vh = np.linalg.svd(centered, full_matrices=False)
                    proj = centered @ vh.T
                    len_mm = float(proj[:, 0].max() - proj[:, 0].min()) + max(pixel_spacing_x, pixel_spacing_y)
                    wid_mm = float(proj[:, 1].max() - proj[:, 1].min()) + min(pixel_spacing_x, pixel_spacing_y)
                else:
                    len_mm = float((pxs.max() - pxs.min() + 1) * pixel_spacing_x)
                    wid_mm = float((pys.max() - pys.min() + 1) * pixel_spacing_y)
                diam_mm = max(len_mm, wid_mm)
                aspect = diam_mm / max(1.0, min(len_mm, wid_mm))
                thickness_mm = 2.0 * float(distance_transform_edt(peak_2d, sampling=(pixel_spacing_y, pixel_spacing_x)).max())

                dists = dist_inner_mm[slc][comp]
                min_d = float(np.percentile(dists, 5))
                mean_d = float(dists.mean())

                zs_g, ys_g, xs_g = np.nonzero(comp)
                zs_g += slc[0].start
                ys_g += slc[1].start
                xs_g += slc[2].start
                cx_native = round(float(pxs.mean() + slc[2].start) * ds_factor, 1)
                cy_native = round(float(pys.mean() + slc[1].start) * ds_factor, 1)
                sig_ratio = round(float(volume[slc][comp].mean()) / max(1.0, med), 3)

                # Classification into cSS (7) vs CMB (6) vs Chronic Hemosiderin Scar (8)
                area_2d_mm2 = float(peak_2d.sum()) * pixel_spacing_x * pixel_spacing_y
                ribbon_ratio = area_2d_mm2 / max(1.0, thickness_mm ** 2)
                lbl_id = 0
                note = ""
                if min_d <= 8.0 and mean_d <= 12.0 and diam_mm >= 6.0 and thickness_mm <= 6.5 and (aspect >= 2.0 or ribbon_ratio >= 2.0):
                    # Cortical Superficial Siderosis (cSS): thin curvilinear cortical hemosiderin ribbon
                    lbl_id = 7
                    note = "Liseré curviligne en hyposignal cortical évocateur d'hémosidérose superficielle (saignement sous-arachnoïdien ancien / angiopathie amyloïde)."
                elif 2.0 <= diam_mm <= 10.5 and cvol_ml < 0.45 and aspect < 2.2 and z_span_mm <= 15.0 and min_d >= 1.2:
                    # Deep basal veins / choroid plexus sit around ratio 0.30-0.38; require darker blooming (<0.28) when deep
                    if mean_d > 16.0 and sig_ratio > 0.28:
                        continue
                    # Cerebral Microbleed (CMB): compact focal round hemosiderin dot (2-10 mm)
                    lbl_id = 6
                    note = "Foyer punctiforme en hyposignal de susceptibilité compatible avec un microsaignement cérébral chronique (microbleed)."
                elif diam_mm > 10.5 and cvol_ml >= 0.25:
                    # Larger non-acute susceptibility scar (e.g., old hematoma cavity / hemosiderin rim)
                    lbl_id = 8
                    note = "Dépôt étendu d'hémosidérine compatible avec une séquelle d'hématome ancien."

                if lbl_id > 0:
                    meta = CHRONIC_META[lbl_id]
                    # Write chronic label into chronic_mask (without overwriting acute labels)
                    chronic_mask[slc][comp] = lbl_id
                    loc_fr = _describe_location(ys_g, xs_g, zs_g, mean_d, meta["category"])
                    findings.append(
                        {
                            "id": 0,
                            "code": meta["code"],
                            "label_fr": meta["label_fr"],
                            "category": meta["category"],
                            "chronology": "Ancien / Chronique",
                            "color_hex": meta["color_hex"],
                            "diameter_mm": round(diam_mm, 1),
                            "volume_ml": round(cvol_ml, 2),
                            "peak_slice_index": pk,
                            "slice_start": z_start,
                            "slice_end": z_end,
                            "centroid_x": cx_native,
                            "centroid_y": cy_native,
                            "signal_ratio": sig_ratio,
                            "location_fr": loc_fr,
                            "clinical_note": note,
                        }
                    )

    # --- PATH B: FLAIR / T2 -> Two-compartment Fazekas Score & Vascular Leukopathy (WMH) ---
    if seq in ("FLAIR", "T2"):
        inner_bm = np.zeros_like(brain_mask)
        for k in range(z_count):
            if brain_mask[k].sum() >= 400:
                inner_bm[k] = binary_erosion(brain_mask[k], iterations=3)

        if seq == "FLAIR":
            wmh_mask = inner_bm & (~acute_buffer) & (volume >= med + 2.2 * sigma)
            wmh_clean = np.zeros_like(wmh_mask)
            for k in range(z_count):
                if wmh_mask[k].sum() >= 10:
                    wmh_clean[k] = binary_opening(wmh_mask[k], iterations=1) & inner_bm[k]

            fazekas_score = _compute_fazekas_score(
                volume=volume,
                brain_mask=brain_mask,
                wmh_clean=wmh_clean,
                seq=seq,
                med=med,
                pixel_spacing_y=pixel_spacing_y,
                pixel_spacing_x=pixel_spacing_x,
                slice_thickness_mm=slice_thickness_mm,
            )

            wmh_vox = int(wmh_clean.sum())
            wmh_vol = round(wmh_vox * voxel_vol_ml, 2)
            if wmh_vol >= 0.40:
                per_z = wmh_clean.sum(axis=(1, 2))
                nz = np.where(per_z > 0)[0]
                pk = int(np.argmax(per_z))
                pys, pxs = np.nonzero(wmh_clean[pk])
                meta = CHRONIC_META[9]
                chronic_mask[wmh_clean] = 9
                findings.append(
                    {
                        "id": 0,
                        "code": meta["code"],
                        "label_fr": f"Leucopathie vasculaire (Fazekas {fazekas_score['global_grade']}/3)",
                        "category": meta["category"],
                        "chronology": "Chronique / Microangiopathie",
                        "color_hex": meta["color_hex"],
                        "diameter_mm": round(float(np.sqrt(per_z[pk] * pixel_spacing_x * pixel_spacing_y)), 1),
                        "volume_ml": wmh_vol,
                        "peak_slice_index": pk,
                        "slice_start": int(nz[0]),
                        "slice_end": int(nz[-1]),
                        "centroid_x": round(float(pxs.mean()) * ds_factor, 1),
                        "centroid_y": round(float(pys.mean()) * ds_factor, 1),
                        "signal_ratio": round(float(volume[wmh_clean].mean()) / max(1.0, med), 3),
                        "location_fr": f"Substance blanche (prédominance {fazekas_score['dominant_compartment']})",
                        "clinical_note": fazekas_score["interpretation_fr"],
                    }
                )

    # Sort chronic findings by clinical priority (cSS, chronic_hematoma, microbleed, leukopathy) then size
    prio = {"siderosis": 0, "chronic_hematoma": 1, "microbleed": 2, "leukopathy": 3}
    findings.sort(key=lambda f: (prio.get(f["category"], 9), -f["diameter_mm"]))
    findings = findings[:15]
    for i, f in enumerate(findings, 1):
        f["id"] = i

    return chronic_mask, findings, fazekas_score


def run_hemorrhage_analysis(
    *,
    case_id: str,
    volume: np.ndarray,
    z_positions: np.ndarray,
    modality: str,
    mri_sequence: str | None,
    pixel_spacing_y: float,
    pixel_spacing_x: float,
    slice_thickness_mm: float,
    glasgow_coma_scale: int,
    patient_age_years: int | None,
) -> dict:
    """Execute full hybrid AI pipeline on a 3D DICOM volume and save the 3D segmentation mask."""
    t0 = time.perf_counter()
    z_count, orig_rows, orig_cols = volume.shape

    # For large clinical matrices (e.g. 512x512x250), perform 3D morphological pipeline on 2x XY grid
    # (exact spacing compensation) and map masks/overlays cleanly back to native resolution (~6x-10x faster).
    ds_factor = 2 if (orig_rows >= 384 and orig_cols >= 384) else 1
    if ds_factor > 1:
        work_vol = volume[:, ::ds_factor, ::ds_factor]
        work_psy = pixel_spacing_y * ds_factor
        work_psx = pixel_spacing_x * ds_factor
    else:
        work_vol = volume
        work_psy = pixel_spacing_y
        work_psx = pixel_spacing_x

    voxel_vol_ml = (work_psy * work_psx * slice_thickness_mm) / 1000.0
    pixel_area_mm2 = work_psy * work_psx

    brain_mask = (
        _extract_brain_mask_ct(work_vol, work_psy, work_psx, slice_thickness_mm)
        if modality == "CT"
        else _extract_brain_mask_mri(work_vol, work_psy, work_psx)
    )

    runner = get_model_runner()
    engine_mode = "radiological_hybrid"
    nn_output = runner.predict_volume(work_vol, modality) if settings.ai_engine_mode != "radiological" else None

    if nn_output is not None:
        label_mask, nn_slice_probs = nn_output
        label_mask = label_mask * brain_mask.astype(np.uint8)
        engine_mode = "pytorch_monai"
        subtype_scores = {i + 1: float(nn_slice_probs[:, i].max()) for i in range(5)}
    else:
        cand_mask = (
            _segment_ct_candidates(work_vol, brain_mask, slice_thickness_mm, work_psy, work_psx)
            if modality == "CT"
            else _segment_mri_candidates(work_vol, brain_mask, mri_sequence, work_psy, work_psx, slice_thickness_mm)
        )
        label_mask, subtype_scores = _classify_components_to_subtypes(
            volume=work_vol,
            brain_mask=brain_mask,
            cand_mask=cand_mask,
            modality=modality,
            pixel_spacing_y=work_psy,
            pixel_spacing_x=work_psx,
            slice_thickness_mm=slice_thickness_mm,
        )

    hem_union = label_mask > 0
    total_voxels = int(hem_union.sum())
    volume_ml = round(total_voxels * voxel_vol_ml, 2)
    hemorrhage_detected = volume_ml >= 0.20

    # Per-subtype breakdown (including per-subtype peak_slice_index & slice_range for direct click navigation)
    subtypes_list: list[dict] = []
    best_code = "NONE"
    best_score = 0.0
    for lbl_id in range(1, 6):
        meta = SUBTYPE_META[lbl_id]
        sub_mask = label_mask == lbl_id
        sub_vox = int(sub_mask.sum())
        sub_vol = round(sub_vox * voxel_vol_ml, 2)
        prob = round(float(subtype_scores.get(lbl_id, 0.02)), 3)
        present = bool(sub_vol >= 0.25 or prob >= 0.50)

        peak_slice_idx = None
        sl_start = None
        sl_end = None
        if sub_vox > 0:
            per_z = sub_mask.sum(axis=(1, 2))
            nonzero_z = np.where(per_z > 0)[0]
            if nonzero_z.size > 0:
                peak_slice_idx = int(np.argmax(per_z))
                sl_start = int(nonzero_z[0])
                sl_end = int(nonzero_z[-1])

        if present and prob > best_score:
            best_score = prob
            best_code = meta["code"]
        subtypes_list.append(
            {
                "code": meta["code"],
                "label_fr": meta["label_fr"],
                "probability": prob,
                "present": present,
                "volume_ml": sub_vol,
                "color_hex": meta["color_hex"],
                "peak_slice_index": peak_slice_idx,
                "slice_start": sl_start,
                "slice_end": sl_end,
            }
        )

    # Extract individual clickable 3D focal hemorrhagic lesions (for direct slice + target focus navigation)
    lesions_list: list[dict] = []
    normal_brain_med = None
    if modality != "CT" and brain_mask.any():
        nb = work_vol[brain_mask & (~hem_union)]
        normal_brain_med = float(np.median(nb)) if nb.size > 50 else 500.0

    for lbl_id in range(1, 6):
        sub_mask = label_mask == lbl_id
        if not sub_mask.any():
            continue
        meta = SUBTYPE_META[lbl_id]
        comp_lbl, n_comp = cc_label(sub_mask)
        for cid in range(1, n_comp + 1):
            comp = comp_lbl == cid
            cvox = int(comp.sum())
            cvol = round(cvox * voxel_vol_ml, 2)
            if cvox < 15 or cvol < 0.25:
                continue
            per_z = comp.sum(axis=(1, 2))
            nz = np.where(per_z > 0)[0]
            pk = int(np.argmax(per_z))
            pys, pxs = np.nonzero(comp[pk])
            cx_native = round(float(pxs.mean()) * ds_factor, 1)
            cy_native = round(float(pys.mean()) * ds_factor, 1)

            cvals = work_vol[comp].astype(np.float32)
            c_mean_hu = round(float(cvals.mean()), 1) if modality == "CT" else None
            c_max_hu = round(float(np.percentile(cvals, 98)), 1) if modality == "CT" else None
            c_sig = (
                round(float(cvals.mean()) / max(1.0, normal_brain_med), 3)
                if (modality != "CT" and normal_brain_med is not None)
                else None
            )
            _, loc_fr, _ = _localize_lesion(comp.astype(np.uint8) * lbl_id, brain_mask, meta["code"])
            lesions_list.append(
                {
                    "id": 0,
                    "subtype": meta["code"],
                    "subtype_label_fr": meta["label_fr"],
                    "color_hex": meta["color_hex"],
                    "volume_ml": cvol,
                    "peak_slice_index": pk,
                    "slice_start": int(nz[0]),
                    "slice_end": int(nz[-1]),
                    "centroid_x": cx_native,
                    "centroid_y": cy_native,
                    "mean_hu": c_mean_hu,
                    "max_hu": c_max_hu,
                    "signal_ratio": c_sig,
                    "location_fr": loc_fr,
                }
            )

    lesions_list.sort(key=lambda item: item["volume_ml"], reverse=True)
    lesions_list = lesions_list[:12]
    for idx_l, item in enumerate(lesions_list, 1):
        item["id"] = idx_l

    if not hemorrhage_detected:
        best_code = "NONE"
        confidence_score = 0.94  # high confidence negative
    else:
        confidence_score = round(max(0.75, best_score), 3)

    # Per-slice metrics & ABC/2 morphometry
    slice_metrics: list[dict] = []
    slice_areas_mm2: list[float] = []
    key_slice_index = z_count // 2
    max_area_mm2 = 0.0

    for k in range(z_count):
        sl_mask = label_mask[k]
        sl_hem = sl_mask > 0
        area_mm2 = float(sl_hem.sum()) * pixel_area_mm2
        slice_areas_mm2.append(area_mm2)

        if area_mm2 > max_area_mm2:
            max_area_mm2 = area_mm2
            key_slice_index = k

        sl_primary = "NONE"
        sl_prob = 0.02
        mean_int = None
        max_int = None
        if sl_hem.sum() >= 5:
            vals = work_vol[k][sl_hem]
            mean_int = round(float(vals.mean()), 1)
            max_int = round(float(vals.max()), 1)
            counts = np.bincount(sl_mask[sl_hem], minlength=6)
            counts[0] = 0
            dom_id = int(np.argmax(counts))
            sl_primary = SUBTYPE_META[dom_id]["code"]
            sl_prob = round(min(0.99, 0.65 + 0.34 * min(1.0, area_mm2 / 350.0)), 3)

        slice_metrics.append(
            {
                "slice_index": k,
                "z_position_mm": round(float(z_positions[k]) if k < len(z_positions) else k * slice_thickness_mm, 2),
                "hemorrhage_area_mm2": round(area_mm2, 1),
                "detected": area_mm2 >= 12.0,
                "primary_subtype": sl_primary,
                "max_probability": sl_prob,
                "mean_intensity": mean_int,
                "max_intensity": max_int,
            }
        )

    # ABC/2 computation (Kothari et al., Stroke 1996)
    a_mm, b_mm, c_mm, volume_abc2_ml = 0.0, 0.0, 0.0, 0.0
    if hemorrhage_detected and max_area_mm2 > 0:
        peak_hem = label_mask[key_slice_index] > 0
        ys, xs = np.nonzero(peak_hem)
        # Principal axes via covariance SVD for rotation-invariant longest diameter A & perpendicular B
        pts_mm = np.column_stack([xs * work_psx, ys * work_psy])
        centered = pts_mm - pts_mm.mean(axis=0)
        if len(centered) >= 4:
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            proj = centered @ vh.T
            a_mm = float(proj[:, 0].max() - proj[:, 0].min())
            b_mm = float(proj[:, 1].max() - proj[:, 1].min())
        else:
            a_mm = float((xs.max() - xs.min() + 1) * work_psx)
            b_mm = float((ys.max() - ys.min() + 1) * work_psy)

        # Standard Kothari slice weighting: >= 75% of max area counts 1.0, 25%-75% counts 0.5, < 25% counts 0
        weighted_slices = 0.0
        for area in slice_areas_mm2:
            ratio = area / max_area_mm2
            if ratio >= 0.75:
                weighted_slices += 1.0
            elif ratio >= 0.25:
                weighted_slices += 0.5
        c_mm = max(slice_thickness_mm, weighted_slices * slice_thickness_mm)
        volume_abc2_ml = round((a_mm / 10.0) * (b_mm / 10.0) * (c_mm / 10.0) / 2.0, 2)

    # Intensity / HU metrics
    mean_hu, max_hu, signal_ratio = None, None, None
    if hemorrhage_detected:
        h_vals = work_vol[hem_union].astype(np.float32)
        if modality == "CT":
            mean_hu = round(float(h_vals.mean()), 1)
            max_hu = round(float(np.percentile(h_vals, 98)), 1)
        else:
            normal_brain = work_vol[brain_mask & (~hem_union)]
            normal_med = float(np.median(normal_brain)) if normal_brain.size > 50 else 500.0
            signal_ratio = round(float(h_vals.mean()) / max(1.0, normal_med), 3)

    # Midline shift & anatomical localization
    mls_mm, mls_dir, mls_overlays = _estimate_midline_shift(
        volume=work_vol,
        brain_mask=brain_mask,
        label_mask=label_mask,
        modality=modality,
        pixel_spacing_x=work_psx,
    )
    hemisphere, location_region, infratentorial = _localize_lesion(label_mask, brain_mask, best_code)
    ivh_present = any(s["code"] == "IVH" and s["present"] for s in subtypes_list)

    # Detect chronic / old hemorrhagic incidents & Fazekas score on MRI (CMB, cSS, chronic scars, WMH)
    chronic_findings: list[dict] = []
    fazekas_score: dict | None = None
    combined_mask = label_mask.copy()
    if modality == "MR":
        chronic_mask, chronic_findings, fazekas_score = _detect_mri_chronic_findings(
            volume=work_vol,
            brain_mask=brain_mask,
            acute_label_mask=label_mask,
            mri_sequence=mri_sequence,
            pixel_spacing_y=work_psy,
            pixel_spacing_x=work_psx,
            slice_thickness_mm=slice_thickness_mm,
            ds_factor=ds_factor,
        )
        # Merge chronic labels (6..9) wherever no acute hemorrhage label (1..5) exists
        merge_spots = (combined_mask == 0) & (chronic_mask > 0)
        combined_mask[merge_spots] = chronic_mask[merge_spots]

    # Upsample combined mask (acute 1..5 + chronic 6..9) & midline overlay coordinates back to original (orig_rows, orig_cols)
    if ds_factor > 1:
        full_mask = np.repeat(np.repeat(combined_mask, ds_factor, axis=1), ds_factor, axis=2)
        full_mask = full_mask[:, :orig_rows, :orig_cols]
        mls_overlays = {
            k: {
                "ideal_x": round(v["ideal_x"] * ds_factor, 2),
                "shifted_x": round(v["shifted_x"] * ds_factor, 2),
                "y_top": round(v["y_top"] * ds_factor, 1),
                "y_bottom": round(v["y_bottom"] * ds_factor, 1),
                "shift_mm": v["shift_mm"],
            }
            for k, v in mls_overlays.items()
        }
    else:
        full_mask = combined_mask

    ich_breakdown = compute_ich_score(
        glasgow_coma_scale=glasgow_coma_scale,
        volume_ml=volume_ml,
        ivh_present=ivh_present,
        infratentorial=infratentorial,
        patient_age_years=patient_age_years,
        hemorrhage_detected=hemorrhage_detected,
    )

    # Save 3D segmentation mask fast (uncompressed npz for instant I/O on large 3D volumes)
    mask_dir = settings.storage_path / "cases" / case_id
    mask_dir.mkdir(parents=True, exist_ok=True)
    mask_path = mask_dir / "segmentation_mask.npz"
    np.savez(str(mask_path), mask=full_mask)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    return {
        "engine_mode": engine_mode,
        "hemorrhage_detected": hemorrhage_detected,
        "confidence_score": confidence_score,
        "primary_subtype": best_code,
        "subtypes": subtypes_list,
        "volume_ml": volume_ml,
        "volume_abc2_ml": volume_abc2_ml,
        "max_diameters_mm": {
            "a_mm": round(a_mm, 1),
            "b_mm": round(b_mm, 1),
            "c_mm": round(c_mm, 1),
        },
        "midline_shift_mm": mls_mm,
        "midline_shift_direction": mls_dir,
        "midline_overlay": mls_overlays,
        "hemisphere": hemisphere,
        "location_region": location_region,
        "infratentorial": infratentorial,
        "ivh_present": ivh_present,
        "mean_hu": mean_hu,
        "max_hu": max_hu,
        "signal_ratio": signal_ratio,
        "ich_score": ich_breakdown["total_score"],
        "ich_score_breakdown": ich_breakdown,
        "estimated_30d_mortality_pct": ich_breakdown["estimated_30d_mortality_pct"],
        "key_slice_index": key_slice_index,
        "slice_metrics": slice_metrics,
        "lesions": lesions_list,
        "chronic_findings": chronic_findings,
        "fazekas_score": fazekas_score,
        "mask_path": str(mask_path),
        "processing_time_ms": elapsed_ms,
    }


def load_segmentation_mask(mask_path: str) -> np.ndarray | None:
    if not mask_path or not Path(mask_path).is_file():
        return None
    return np.load(mask_path)["mask"]
