"use client";

import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertOctagon,
  ArrowUpRight,
  Brain,
  CheckCircle2,
  Cpu,
  Crosshair,
  Gauge,
  History,
  MoveHorizontal,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import type { ChronicFinding, DetectedLesion, PatientCaseDetail } from "@/types/medical";
import MedicalTooltip from "@/components/MedicalTooltip";

export interface FocusTarget {
  sliceIndex: number;
  x: number;
  y: number;
  label: string;
  color: string;
}

interface AnalysisPanelProps {
  patientCase: PatientCaseDetail;
  currentSliceIndex: number;
  analyzing: boolean;
  onReanalyze: () => void;
  onUpdateClinical: (payload: { glasgow_coma_scale?: number; patient_age_years?: number }) => Promise<void>;
  onJumpToSlice: (sliceIndex: number, target?: FocusTarget | null) => void;
}

const MLS_DIRECTION_FR: Record<string, string> = {
  left_to_right: "Gauche → Droite",
  right_to_left: "Droite → Gauche",
  none: "Centrée",
};

export default function AnalysisPanel({
  patientCase,
  currentSliceIndex,
  analyzing,
  onReanalyze,
  onUpdateClinical,
  onJumpToSlice,
}: AnalysisPanelProps) {
  const analysis = patientCase.latest_analysis;
  const [gcs, setGcs] = useState<number>(patientCase.glasgow_coma_scale);
  const [age, setAge] = useState<string>(
    patientCase.patient_age_years != null ? String(patientCase.patient_age_years) : ""
  );
  const [savingParams, setSavingParams] = useState(false);

  useEffect(() => {
    setGcs(patientCase.glasgow_coma_scale);
    setAge(patientCase.patient_age_years != null ? String(patientCase.patient_age_years) : "");
  }, [patientCase.id, patientCase.glasgow_coma_scale, patientCase.patient_age_years]);

  const handleApplyClinical = async () => {
    setSavingParams(true);
    try {
      const parsedAge = age.trim() === "" ? undefined : Math.max(0, Math.min(120, Number(age)));
      await onUpdateClinical({
        glasgow_coma_scale: gcs,
        patient_age_years: Number.isNaN(parsedAge) ? undefined : parsedAge,
      });
    } finally {
      setSavingParams(false);
    }
  };

  if (!analysis) {
    return (
      <div className="flex flex-col items-center justify-center gap-3 p-8 text-center">
        <Brain className="h-10 w-10 text-slate-600" />
        <p className="text-sm text-slate-300">Aucune analyse IA exécutée pour cette série DICOM.</p>
        <button
          onClick={onReanalyze}
          disabled={analyzing}
          className="inline-flex items-center gap-2 rounded-lg bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${analyzing ? "animate-spin" : ""}`} />
          Lancer l&apos;analyse IA
        </button>
      </div>
    );
  }

  const positive = analysis.hemorrhage_detected;
  const criticalMls = analysis.midline_shift_mm >= 5.0;
  const lesions: DetectedLesion[] = analysis.lesions || [];
  const chronicFindings: ChronicFinding[] = analysis.chronic_findings || [];

  const handleLesionClick = (lesion: DetectedLesion) => {
    onJumpToSlice(lesion.peak_slice_index, {
      sliceIndex: lesion.peak_slice_index,
      x: lesion.centroid_x,
      y: lesion.centroid_y,
      label: `#${lesion.id} ${lesion.subtype} (${lesion.volume_ml.toFixed(1)} mL)`,
      color: lesion.color_hex,
    });
  };

  const handleChronicClick = (cf: ChronicFinding) => {
    onJumpToSlice(cf.peak_slice_index, {
      sliceIndex: cf.peak_slice_index,
      x: cf.centroid_x,
      y: cf.centroid_y,
      label: `${cf.code} Ø${cf.diameter_mm.toFixed(1)}mm`,
      color: cf.color_hex,
    });
  };

  return (
    <div className="space-y-3.5 p-3">
      {/* Detection Status Banner */}
      <div
        className={`rounded-xl border p-3 ${
          positive
            ? "border-rose-500/40 bg-rose-500/10"
            : "border-emerald-500/40 bg-emerald-500/10"
        }`}
      >
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-start gap-2.5">
            {positive ? (
              <AlertOctagon className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
            ) : (
              <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-400" />
            )}
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className={`text-sm font-bold ${positive ? "text-rose-200" : "text-emerald-200"}`}>
                  {positive
                    ? `Hémorragie détectée — ${analysis.primary_subtype}`
                    : "Aucune hémorragie caractérisée"}
                </span>
                <span className="rounded bg-slate-950/60 px-1.5 py-0.5 font-mono text-[10px] text-slate-200">
                  Confiance {Math.round(analysis.confidence_score * 100)}%
                </span>
              </div>
              <p className="mt-1 text-xs text-slate-300">{analysis.location_region}</p>
            </div>
          </div>

          <button
            onClick={onReanalyze}
            disabled={analyzing}
            title="Relancer le pipeline IA"
            className="rounded-lg border border-pacs-border bg-pacs-card p-1.5 text-slate-300 hover:bg-pacs-hover disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${analyzing ? "animate-spin text-sky-400" : ""}`} />
          </button>
        </div>

        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[10px] text-slate-400">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1 rounded bg-slate-900/80 px-1.5 py-0.5">
              <Cpu className="h-3 w-3 text-sky-400" />
              {analysis.engine_mode === "pytorch_monai" ? "PyTorch / MONAI" : "Hybride Radiologique 3D"}
            </span>
            <span>{analysis.processing_time_ms} ms</span>
            <span>•</span>
            <span>{analysis.infratentorial ? "Fosse postérieure" : "Sus-tentoriel"}</span>
            {analysis.ivh_present && (
              <span className="rounded bg-orange-500/20 px-1.5 py-0.5 font-semibold text-orange-300">
                Extension IVH
              </span>
            )}
          </div>
          {positive && (
            <button
              type="button"
              onClick={() => onJumpToSlice(analysis.key_slice_index, null)}
              className="inline-flex items-center gap-1 rounded bg-sky-500/20 px-2 py-0.5 font-semibold text-sky-300 hover:bg-sky-500/30"
            >
              Coupe clé #{analysis.key_slice_index + 1}
              <ArrowUpRight className="h-3 w-3" />
            </button>
          )}
        </div>
      </div>

      {/* Clickable Detected Focal Hemorrhages (Direct Slice + Reticle Navigation) */}
      {lesions.length > 0 && (
        <div className="rounded-lg border border-pacs-border bg-pacs-card p-3 space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-200">
              <Crosshair className="h-3.5 w-3.5 text-rose-400" />
              Foyers détectés ({lesions.length})
            </h3>
            <span className="text-[10px] text-slate-400">Cliquez pour afficher la coupe</span>
          </div>

          <div className="space-y-1.5 max-h-52 overflow-y-auto pr-0.5">
            {lesions.map((l) => {
              const isOnSlice = currentSliceIndex === l.peak_slice_index;
              return (
                <button
                  key={`${l.id}-${l.subtype}`}
                  type="button"
                  onClick={() => handleLesionClick(l)}
                  className={`w-full text-left rounded-lg border px-2.5 py-2 transition ${
                    isOnSlice
                      ? "border-sky-400/70 bg-sky-500/15 ring-1 ring-sky-400/30"
                      : "border-pacs-border/80 bg-[#0b1120] hover:border-slate-500 hover:bg-pacs-hover/80"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        className="h-2.5 w-2.5 shrink-0 rounded-full"
                        style={{ backgroundColor: l.color_hex }}
                      />
                      <MedicalTooltip term={l.subtype} align="left">
                        <span className="font-mono text-xs font-bold text-white">
                          #{l.id} {l.subtype}
                        </span>
                      </MedicalTooltip>
                      <span className="font-mono text-xs font-semibold text-rose-300">
                        {l.volume_ml.toFixed(1)} mL
                      </span>
                    </div>
                    <span className="inline-flex items-center gap-0.5 rounded bg-sky-500/20 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-sky-300 shrink-0">
                      Coupe #{l.peak_slice_index + 1}
                      <ArrowUpRight className="h-3 w-3" />
                    </span>
                  </div>
                  <div className="mt-1 flex items-center justify-between gap-2 text-[10px] text-slate-400">
                    <span className="truncate">{l.location_fr}</span>
                    <span className="shrink-0 font-mono">
                      {l.mean_hu != null
                        ? `${l.mean_hu.toFixed(0)} HU (pic ${l.max_hu?.toFixed(0)})`
                        : l.signal_ratio != null
                          ? `ratio ${l.signal_ratio.toFixed(2)}`
                          : `c.${l.slice_start + 1}–${l.slice_end + 1}`}
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Clickable Chronic / Old Hemorrhagic Incidents on MRI (CMB, cSS, Scars, WMH) */}
      {(patientCase.modality === "MR" || chronicFindings.length > 0) && (
        <div className="rounded-lg border border-indigo-500/30 bg-indigo-950/20 p-3 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-indigo-200">
              <History className="h-3.5 w-3.5 text-pink-400" />
              Anciens incidents &amp; Séquelles IRM ({chronicFindings.length})
            </h3>
            {chronicFindings.length > 0 && (
              <span className="text-[10px] text-slate-400">Cliquez pour visualiser</span>
            )}
          </div>

          {chronicFindings.length === 0 ? (
            <p className="text-[11px] text-slate-400">
              Aucun microbleed (CMB), hémosidérose corticale (cSS) ou séquelle chronique détecté sur cette séquence
              {patientCase.mri_sequence ? ` (${patientCase.mri_sequence})` : ""}.
            </p>
          ) : (
            <>
              <div className="flex flex-wrap gap-1.5 text-[10px]">
                {chronicFindings.filter((c) => c.code === "CMB").length > 0 && (
                  <MedicalTooltip term="CMB" align="left">
                    <span className="rounded bg-pink-500/20 px-1.5 py-0.5 font-semibold text-pink-200">
                      {chronicFindings.filter((c) => c.code === "CMB").length} Microbleed(s)
                    </span>
                  </MedicalTooltip>
                )}
                {chronicFindings.filter((c) => c.code === "CSS").length > 0 && (
                  <MedicalTooltip term="CSS" align="left">
                    <span className="rounded bg-teal-500/20 px-1.5 py-0.5 font-semibold text-teal-200">
                      {chronicFindings.filter((c) => c.code === "CSS").length} Hémosidérose(s) cSS
                    </span>
                  </MedicalTooltip>
                )}
                {chronicFindings.filter((c) => c.code === "CHRONIC_SCAR").length > 0 && (
                  <MedicalTooltip term="CHRONIC_SCAR" align="left">
                    <span className="rounded bg-indigo-500/25 px-1.5 py-0.5 font-semibold text-indigo-200">
                      {chronicFindings.filter((c) => c.code === "CHRONIC_SCAR").length} Séquelle(s) ancienne(s)
                    </span>
                  </MedicalTooltip>
                )}
                {chronicFindings.filter((c) => c.code === "WMH").length > 0 && (
                  <MedicalTooltip term="WMH" align="left">
                    <span className="rounded bg-sky-500/20 px-1.5 py-0.5 font-semibold text-sky-200">
                      Leucopathie FLAIR (WMH)
                    </span>
                  </MedicalTooltip>
                )}
              </div>

              <div className="space-y-1.5 max-h-52 overflow-y-auto pr-0.5">
                {chronicFindings.map((cf) => {
                  const isOnSlice = currentSliceIndex === cf.peak_slice_index;
                  return (
                    <button
                      key={`${cf.id}-${cf.code}`}
                      type="button"
                      onClick={() => handleChronicClick(cf)}
                      className={`w-full text-left rounded-lg border px-2.5 py-2 transition ${
                        isOnSlice
                          ? "border-pink-400/70 bg-pink-500/15 ring-1 ring-pink-400/30"
                          : "border-pacs-border/80 bg-[#0b1120] hover:border-indigo-400/60 hover:bg-pacs-hover/80"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2 min-w-0">
                          <span
                            className="h-2.5 w-2.5 shrink-0 rounded-full"
                            style={{ backgroundColor: cf.color_hex }}
                          />
                          <MedicalTooltip term={cf.code} align="left">
                            <span className="font-mono text-xs font-bold text-white">{cf.code}</span>
                          </MedicalTooltip>
                          <span className="truncate text-[11px] text-slate-200">{cf.label_fr}</span>
                        </div>
                        <span className="inline-flex items-center gap-0.5 rounded bg-indigo-500/25 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-indigo-200 shrink-0">
                          Coupe #{cf.peak_slice_index + 1}
                          <ArrowUpRight className="h-3 w-3" />
                        </span>
                      </div>
                      <div className="mt-1 flex items-center justify-between gap-2 text-[10px] text-slate-400">
                        <span className="truncate">{cf.location_fr}</span>
                        <span className="shrink-0 font-mono text-slate-300">
                          Ø {cf.diameter_mm.toFixed(1)} mm • {cf.volume_ml.toFixed(2)} mL
                        </span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </>
          )}
        </div>
      )}

      {/* Two-Compartment Fazekas Score Card (on FLAIR / T2 MRI) */}
      {analysis.fazekas_score?.available && (
        <div className="rounded-lg border border-sky-500/35 bg-sky-950/20 p-3 space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <MedicalTooltip term="Fazekas" showIcon align="left">
              <span className="text-xs font-bold uppercase tracking-wider text-sky-200">
                Score de Fazekas (FLAIR)
              </span>
            </MedicalTooltip>
            <div className="flex items-center gap-1.5 font-mono">
              <span className="rounded bg-sky-500/25 px-2 py-0.5 text-xs font-bold text-sky-200">
                Grade {analysis.fazekas_score.global_grade} / 3
              </span>
              <span className="rounded bg-slate-900 px-1.5 py-0.5 text-[10px] text-slate-300">
                Total {analysis.fazekas_score.total_score}/6
              </span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="rounded-lg border border-pacs-border bg-[#0b1120] p-2">
              <div className="flex items-center justify-between text-[10px] text-slate-400">
                <MedicalTooltip term="PVWMH" align="left">
                  <span>Périventriculaire (PVWMH)</span>
                </MedicalTooltip>
                <span className="font-mono font-bold text-sky-300">
                  {analysis.fazekas_score.pvwmh_grade} / 3
                </span>
              </div>
              <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-900">
                <div
                  className="h-full rounded-full bg-sky-400"
                  style={{ width: `${Math.max(4, (analysis.fazekas_score.pvwmh_grade / 3) * 100)}%` }}
                />
              </div>
              <div className="mt-1 font-mono text-[10px] text-slate-400">
                {analysis.fazekas_score.pvwmh_volume_ml.toFixed(1)} mL
              </div>
            </div>

            <div className="rounded-lg border border-pacs-border bg-[#0b1120] p-2">
              <div className="flex items-center justify-between text-[10px] text-slate-400">
                <MedicalTooltip term="DWMH" align="right">
                  <span>Profonde (DWMH)</span>
                </MedicalTooltip>
                <span className="font-mono font-bold text-cyan-300">
                  {analysis.fazekas_score.dwmh_grade} / 3
                </span>
              </div>
              <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-900">
                <div
                  className="h-full rounded-full bg-cyan-400"
                  style={{ width: `${Math.max(4, (analysis.fazekas_score.dwmh_grade / 3) * 100)}%` }}
                />
              </div>
              <div className="mt-1 font-mono text-[10px] text-slate-400">
                {analysis.fazekas_score.dwmh_volume_ml.toFixed(1)} mL
              </div>
            </div>
          </div>

          <p className="text-[11px] leading-relaxed text-slate-300">
            {analysis.fazekas_score.interpretation_fr}
          </p>
        </div>
      )}

      {/* 4 Clinical KPI Cards */}
      <div className="grid grid-cols-2 gap-2">
        {/* Volume */}
        <div className="rounded-lg border border-pacs-border bg-pacs-card p-2.5">
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <span>Volume hématome</span>
            <Activity className="h-3.5 w-3.5 text-rose-400" />
          </div>
          <div className="mt-1 flex items-baseline gap-1.5">
            <span className="font-mono text-xl font-bold text-white">
              {analysis.volume_ml.toFixed(1)}
            </span>
            <span className="text-xs text-slate-400">mL</span>
          </div>
          <div className="mt-1 text-[10px] text-slate-400">
            <MedicalTooltip term="ABC/2" align="left">
              <span>ABC/2</span>
            </MedicalTooltip>{" "}
            : <span className="font-mono text-slate-200">{analysis.volume_abc2_ml.toFixed(1)} mL</span>
          </div>
          <div className="text-[10px] font-mono text-slate-500">
            {analysis.max_diameters_mm.a_mm}×{analysis.max_diameters_mm.b_mm}×{analysis.max_diameters_mm.c_mm} mm
          </div>
        </div>

        {/* Midline Shift */}
        <div
          className={`rounded-lg border p-2.5 ${
            criticalMls
              ? "border-amber-500/50 bg-amber-500/10"
              : "border-pacs-border bg-pacs-card"
          }`}
        >
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <MedicalTooltip term="MLS" showIcon align="right">
              <span>Déviation médiane</span>
            </MedicalTooltip>
            <MoveHorizontal className={`h-3.5 w-3.5 ${criticalMls ? "text-amber-400" : "text-sky-400"}`} />
          </div>
          <div className="mt-1 flex items-baseline gap-1.5">
            <span className={`font-mono text-xl font-bold ${criticalMls ? "text-amber-300" : "text-white"}`}>
              {analysis.midline_shift_mm.toFixed(1)}
            </span>
            <span className="text-xs text-slate-400">mm</span>
          </div>
          <div className="mt-1 text-[10px] text-slate-300">
            {MLS_DIRECTION_FR[analysis.midline_shift_direction] || "Centrée"}
          </div>
          {criticalMls && (
            <div className="mt-0.5 text-[10px] font-semibold text-amber-300">
              Seuil critique ≥ 5 mm
            </div>
          )}
        </div>

        {/* Density HU or MRI Signal */}
        <div className="rounded-lg border border-pacs-border bg-pacs-card p-2.5">
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <MedicalTooltip term={patientCase.modality === "CT" ? "HU" : patientCase.mri_sequence || "MR"} showIcon align="left">
              <span>
                {patientCase.modality === "CT"
                  ? "Densité Hounsfield"
                  : `Signal IRM ${patientCase.mri_sequence || ""}`}
              </span>
            </MedicalTooltip>
            <Gauge className="h-3.5 w-3.5 text-sky-400" />
          </div>
          {patientCase.modality === "CT" ? (
            <>
              <div className="mt-1 flex items-baseline gap-1.5">
                <span className="font-mono text-xl font-bold text-white">
                  {analysis.mean_hu != null ? analysis.mean_hu.toFixed(0) : "—"}
                </span>
                <span className="text-xs text-slate-400">HU moy.</span>
              </div>
              <div className="mt-1 text-[10px] text-slate-400">
                Pic 98e pct :{" "}
                <span className="font-mono text-slate-200">
                  {analysis.max_hu != null ? `${analysis.max_hu.toFixed(0)} HU` : "—"}
                </span>
              </div>
            </>
          ) : (
            <>
              <div className="mt-1 flex items-baseline gap-1.5">
                <span className="font-mono text-xl font-bold text-white">
                  {analysis.signal_ratio != null ? analysis.signal_ratio.toFixed(2) : "—"}
                </span>
                <span className="text-xs text-slate-400">ratio</span>
              </div>
              <div className="mt-1 text-[10px] text-slate-400">
                {analysis.signal_ratio != null && analysis.signal_ratio < 0.6
                  ? "Hyposignal (susceptibilité)"
                  : "Hypersignal relatif"}
              </div>
            </>
          )}
        </div>

        {/* ICH Score */}
        <div className="rounded-lg border border-pacs-border bg-pacs-card p-2.5">
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <MedicalTooltip term="ICH" showIcon align="right">
              <span>Score ICH (Hemphill)</span>
            </MedicalTooltip>
            <span className="rounded bg-slate-800 px-1 font-mono text-[10px] text-amber-300">0–6</span>
          </div>
          <div className="mt-1 flex items-baseline gap-1.5">
            <span className="font-mono text-xl font-bold text-amber-300">
              {analysis.ich_score}
            </span>
            <span className="text-xs text-slate-400">/ 6</span>
          </div>
          <div className="mt-1 text-[10px] text-slate-400">
            Mort. 30j réf. :{" "}
            <span className="font-mono font-semibold text-slate-200">
              ~{analysis.estimated_30d_mortality_pct.toFixed(0)}%
            </span>
          </div>
        </div>
      </div>

      {/* Interactive ICH Score Clinical Parameters (GCS & Age) */}
      <div className="rounded-lg border border-pacs-border bg-[#0c1322] p-2.5 space-y-2">
        <div className="flex items-center justify-between text-[11px] font-semibold text-slate-300">
          <span>Paramètres cliniques (Score ICH temps réel)</span>
          <button
            type="button"
            onClick={handleApplyClinical}
            disabled={savingParams}
            className="rounded bg-sky-500/20 px-2 py-0.5 text-[10px] font-semibold text-sky-300 hover:bg-sky-500/30 disabled:opacity-50"
          >
            {savingParams ? "Calcul..." : "Recalculer"}
          </button>
        </div>
        <div className="grid grid-cols-2 gap-2 text-xs">
          <label className="space-y-1">
            <span className="text-[10px] text-slate-400">
              <MedicalTooltip term="GCS" align="left">
                <span>Glasgow (GCS 3–15)</span>
              </MedicalTooltip>
            </span>
            <input
              type="number"
              min={3}
              max={15}
              value={gcs}
              onChange={(e) => setGcs(Math.max(3, Math.min(15, Number(e.target.value) || 3)))}
              className="w-full rounded border border-pacs-border bg-pacs-bg px-2 py-1 font-mono text-xs text-white focus:border-sky-500 focus:outline-none"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[10px] text-slate-400">Âge (ans, ≥80 = +1 pt)</span>
            <input
              type="number"
              min={0}
              max={120}
              placeholder="ex. 68"
              value={age}
              onChange={(e) => setAge(e.target.value)}
              className="w-full rounded border border-pacs-border bg-pacs-bg px-2 py-1 font-mono text-xs text-white focus:border-sky-500 focus:outline-none"
            />
          </label>
        </div>
        <div className="flex flex-wrap gap-1.5 text-[10px] text-slate-400">
          <span className="rounded bg-slate-900 px-1.5 py-0.5">
            GCS: +{analysis.ich_score_breakdown.gcs_points}
          </span>
          <span className="rounded bg-slate-900 px-1.5 py-0.5">
            Vol≥30mL: +{analysis.ich_score_breakdown.volume_points}
          </span>
          <span className="rounded bg-slate-900 px-1.5 py-0.5">
            IVH: +{analysis.ich_score_breakdown.ivh_points}
          </span>
          <span className="rounded bg-slate-900 px-1.5 py-0.5">
            Infra: +{analysis.ich_score_breakdown.infratentorial_points}
          </span>
          <span className="rounded bg-slate-900 px-1.5 py-0.5">
            Âge≥80: +{analysis.ich_score_breakdown.age_points}
          </span>
        </div>
      </div>

      {/* 5 Subtypes Classification Breakdown (Clickable rows!) */}
      <div className="rounded-lg border border-pacs-border bg-pacs-card p-3 space-y-2.5">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Classification des sous-types (5 classes)
          </h3>
          {positive && <span className="text-[10px] text-slate-400">Cliquable</span>}
        </div>
        <div className="space-y-1.5">
          {analysis.subtypes.map((st) => {
            const pct = Math.round(st.probability * 100);
            const targetSlice = st.peak_slice_index ?? (st.present ? analysis.key_slice_index : null);
            const clickable = st.present && targetSlice != null;
            const matchingLesion = lesions.find((l) => l.subtype === st.code);

            return (
              <div
                key={st.code}
                role={clickable ? "button" : undefined}
                tabIndex={clickable ? 0 : undefined}
                onClick={() => {
                  if (!clickable || targetSlice == null) return;
                  if (matchingLesion) {
                    handleLesionClick(matchingLesion);
                  } else {
                    onJumpToSlice(targetSlice, null);
                  }
                }}
                onKeyDown={(e) => {
                  if (clickable && (e.key === "Enter" || e.key === " ") && targetSlice != null) {
                    e.preventDefault();
                    if (matchingLesion) handleLesionClick(matchingLesion);
                    else onJumpToSlice(targetSlice, null);
                  }
                }}
                className={`rounded-lg p-1.5 transition ${
                  clickable
                    ? "cursor-pointer hover:bg-pacs-hover/90 ring-1 ring-transparent hover:ring-sky-500/40"
                    : ""
                }`}
              >
                <div className="flex items-center justify-between text-xs">
                  <div className="flex items-center gap-2 min-w-0">
                    <span
                      className="h-2.5 w-2.5 shrink-0 rounded-full"
                      style={{ backgroundColor: st.color_hex }}
                    />
                    <MedicalTooltip term={st.code} align="left">
                      <span className="font-mono font-bold text-slate-100">{st.code}</span>
                    </MedicalTooltip>
                    <span className="truncate text-[11px] text-slate-400">{st.label_fr}</span>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    {clickable && targetSlice != null && (
                      <span className="inline-flex items-center gap-0.5 rounded bg-sky-500/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-sky-300">
                        c.#{targetSlice + 1}
                        <ArrowUpRight className="h-2.5 w-2.5" />
                      </span>
                    )}
                    {st.volume_ml > 0 && (
                      <span className="font-mono text-[10px] text-slate-300">
                        {st.volume_ml.toFixed(1)} mL
                      </span>
                    )}
                    <span
                      className={`w-9 text-right font-mono text-xs font-semibold ${
                        st.present ? "text-white" : "text-slate-500"
                      }`}
                    >
                      {pct}%
                    </span>
                  </div>
                </div>
                <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-900">
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{
                      width: `${Math.max(3, pct)}%`,
                      backgroundColor: st.present ? st.color_hex : "#334155",
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Anonymization Audit Trail */}
      <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/5 p-2.5 text-[11px] text-slate-300">
        <div className="flex items-center gap-1.5 font-semibold text-emerald-300">
          <ShieldCheck className="h-3.5 w-3.5" />
          Audit d&apos;anonymisation DICOM (HIPAA / RGPD)
        </div>
        <p className="mt-1 text-[10px] text-slate-400">
          {patientCase.anonymization_summary.files_processed} coupes DICOM anonymisées • UIDs régénérés •{" "}
          {patientCase.anonymization_summary.tags_scrubbed.length} balises PHI purgées (
          {patientCase.anonymization_summary.tags_scrubbed.slice(0, 4).join(", ")}
          {patientCase.anonymization_summary.tags_scrubbed.length > 4 ? "…" : ""}).
        </p>
      </div>
    </div>
  );
}
