"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BookOpen,
  Brain,
  Cpu,
  Database,
  FileText,
  FileUp,
  FlaskConical,
  Loader2,
  ShieldAlert,
} from "lucide-react";
import AnalysisPanel, { type FocusTarget } from "@/components/AnalysisPanel";
import DicomViewer from "@/components/DicomViewer";
import GlossaryModal from "@/components/GlossaryModal";
import ReportPanel from "@/components/ReportPanel";
import SidebarCases from "@/components/SidebarCases";
import UploadModal, { type UploadProgressInfo } from "@/components/UploadModal";
import {
  deleteCase,
  fetchCapabilities,
  fetchCaseDetail,
  fetchCases,
  regenerateClinicalReport,
  runCaseAnalysis,
  saveClinicianNotes,
  seedDemoCases,
  updateClinicalParams,
  uploadDicomSeries,
} from "@/lib/api";
import type { PatientCaseDetail, PatientCaseSummary, SystemCapabilities } from "@/types/medical";

export default function WorkstationPage() {
  const [capabilities, setCapabilities] = useState<SystemCapabilities | null>(null);
  const [cases, setCases] = useState<PatientCaseSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [activeCase, setActiveCase] = useState<PatientCaseDetail | null>(null);
  const [sliceIndex, setSliceIndex] = useState<number>(0);
  const [focusTarget, setFocusTarget] = useState<FocusTarget | null>(null);
  const [rightTab, setRightTab] = useState<"analysis" | "report">("analysis");

  const [loadingInit, setLoadingInit] = useState(true);
  const [loadingCase, setLoadingCase] = useState(false);
  const [seedingDemo, setSeedingDemo] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [regeneratingReport, setRegeneratingReport] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [glossaryOpen, setGlossaryOpen] = useState(false);
  const [bannerError, setBannerError] = useState<string | null>(null);

  const loadCaseList = useCallback(async (selectCaseId?: string) => {
    const list = await fetchCases();
    setCases(list);
    if (selectCaseId) {
      setSelectedId(selectCaseId);
    } else if (list.length > 0) {
      setSelectedId((prev) => (prev && list.some((c) => c.id === prev) ? prev : list[0].id));
    } else {
      setSelectedId(null);
      setActiveCase(null);
    }
  }, []);

  useEffect(() => {
    (async () => {
      try {
        const [cap] = await Promise.all([fetchCapabilities(), loadCaseList()]);
        setCapabilities(cap);
        setBannerError(null);
      } catch (err) {
        setBannerError(
          err instanceof Error
            ? `Impossible de joindre le backend FastAPI (${err.message}). Vérifiez que le serveur tourne sur le port 8000.`
            : "Erreur de connexion au serveur backend."
        );
      } finally {
        setLoadingInit(false);
      }
    })();
  }, [loadCaseList]);

  useEffect(() => {
    if (!selectedId) return;
    let cancelled = false;
    setLoadingCase(true);
    (async () => {
      try {
        const detail = await fetchCaseDetail(selectedId);
        if (!cancelled) {
          setActiveCase(detail);
          setFocusTarget(null);
          const defaultSlice =
            detail.latest_analysis?.key_slice_index ?? Math.floor(detail.num_slices / 2);
          setSliceIndex(Math.max(0, Math.min(detail.num_slices - 1, defaultSlice)));
        }
      } catch (err) {
        if (!cancelled) {
          setBannerError(err instanceof Error ? err.message : "Erreur de chargement du dossier.");
        }
      } finally {
        if (!cancelled) setLoadingCase(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [selectedId]);

  const handleSeedDemo = async () => {
    setSeedingDemo(true);
    setBannerError(null);
    try {
      const res = await seedDemoCases();
      const firstId = res.created_cases[0]?.id;
      await loadCaseList(firstId);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Erreur lors de la création des cas démo.");
    } finally {
      setSeedingDemo(false);
    }
  };

  const handleUpload = async (params: {
    files: File[];
    clinicalLabel: string;
    patientAgeYears?: number | null;
    patientSex?: string;
    glasgowComaScale: number;
    onProgress?: (info: UploadProgressInfo) => void;
  }) => {
    const created = await uploadDicomSeries(params);
    await loadCaseList(created.id);
    setActiveCase(created);
    const keySlice = created.latest_analysis?.key_slice_index ?? Math.floor(created.num_slices / 2);
    setSliceIndex(keySlice);
  };

  const handleDelete = async (id: string) => {
    await deleteCase(id);
    await loadCaseList();
  };

  const handleReanalyze = async () => {
    if (!activeCase) return;
    setAnalyzing(true);
    try {
      await runCaseAnalysis(activeCase.id);
      const updated = await fetchCaseDetail(activeCase.id);
      setActiveCase(updated);
      await loadCaseList(activeCase.id);
    } finally {
      setAnalyzing(false);
    }
  };

  const handleUpdateClinical = async (payload: {
    glasgow_coma_scale?: number;
    patient_age_years?: number;
  }) => {
    if (!activeCase) return;
    const updated = await updateClinicalParams(activeCase.id, payload);
    setActiveCase(updated);
    await loadCaseList(activeCase.id);
  };

  const handleRegenerateReport = async (provider: string) => {
    if (!activeCase) return;
    setRegeneratingReport(true);
    try {
      await regenerateClinicalReport(activeCase.id, provider);
      const updated = await fetchCaseDetail(activeCase.id);
      setActiveCase(updated);
    } finally {
      setRegeneratingReport(false);
    }
  };

  const handleSaveNotes = async (notes: string) => {
    if (!activeCase) return;
    await saveClinicianNotes(activeCase.id, notes);
    const updated = await fetchCaseDetail(activeCase.id);
    setActiveCase(updated);
  };

  return (
    <div className="flex h-screen flex-col bg-pacs-bg text-slate-100 overflow-hidden">
      {/* Top Clinical Workstation Header */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-pacs-border bg-[#0b111f] px-4 py-2.5">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-sky-500 to-rose-500 shadow-lg shadow-sky-950/50">
            <Brain className="h-5 w-5 text-white" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-bold tracking-tight text-white">NeuroHemo AI</h1>
              <span className="rounded bg-sky-500/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-sky-300">
                DICOM CT &amp; IRM
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Station d&apos;analyse des AVC hémorragiques — Segmentation 3D, Volumétrie, MLS &amp; Synthèse LLM
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {capabilities && (
            <div className="hidden xl:flex items-center gap-1.5 rounded-lg border border-pacs-border bg-pacs-card px-2.5 py-1.5 text-[11px] text-slate-300">
              <Cpu className="h-3.5 w-3.5 text-sky-400" />
              <span>
                {capabilities.weights_loaded
                  ? `PyTorch ${capabilities.cuda_available ? "CUDA" : "CPU"}`
                  : "Moteur hybride local"}
              </span>
            </div>
          )}

          <button
            type="button"
            onClick={() => setGlossaryOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-pacs-border bg-pacs-card px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-pacs-hover"
            title="Voir la définition des abréviations médicales (IPH, SDH, WMH, CMB, cSS, MLS...)"
          >
            <BookOpen className="h-3.5 w-3.5 text-sky-400" />
            Glossaire
          </button>

          <button
            type="button"
            onClick={handleSeedDemo}
            disabled={seedingDemo}
            className="inline-flex items-center gap-1.5 rounded-lg border border-violet-500/40 bg-violet-500/15 px-3 py-1.5 text-xs font-semibold text-violet-200 transition hover:bg-violet-500/25 disabled:opacity-50"
          >
            {seedingDemo ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <FlaskConical className="h-3.5 w-3.5" />
            )}
            {seedingDemo ? "Génération DICOM..." : "Charger cas démo CT & IRM"}
          </button>

          <button
            type="button"
            onClick={() => setUploadOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-sky-400"
          >
            <FileUp className="h-3.5 w-3.5" />
            Importer DICOM (.dcm / .zip)
          </button>
        </div>
      </header>

      {/* Error Banner if Backend Unreachable */}
      {bannerError && (
        <div className="flex items-center gap-2 border-b border-rose-500/30 bg-rose-500/10 px-4 py-2 text-xs text-rose-200">
          <ShieldAlert className="h-4 w-4 shrink-0 text-rose-400" />
          <span>{bannerError}</span>
        </div>
      )}

      {/* Global Activity Progress Bar */}
      {(loadingInit || loadingCase || analyzing || seedingDemo || regeneratingReport) && (
        <div className="relative h-1 w-full overflow-hidden bg-slate-900">
          <div className="h-full w-full animate-pulse bg-gradient-to-r from-sky-500 via-violet-500 to-cyan-400" />
        </div>
      )}

      {/* Main 3-Pane PACS Workspace */}
      <main className="grid flex-1 grid-cols-1 gap-3 p-3 overflow-hidden lg:grid-cols-[270px_minmax(0,1fr)_390px]">
        {/* Left: Anonymized Patient Cases */}
        <div className="min-h-0 overflow-hidden">
          <SidebarCases
            cases={cases}
            selectedId={selectedId}
            onSelect={(id) => setSelectedId(id)}
            onDelete={handleDelete}
          />
        </div>

        {/* Center: Interactive 16-bit DICOM Viewer */}
        <div className="relative min-h-0 overflow-hidden">
          {(loadingCase || analyzing) && activeCase && (
            <div className="absolute inset-0 z-20 flex items-center justify-center rounded-xl bg-slate-950/65 backdrop-blur-[2px]">
              <div className="flex items-center gap-2.5 rounded-xl border border-sky-500/30 bg-pacs-panel px-4 py-2.5 text-xs font-medium text-sky-200 shadow-2xl">
                <Loader2 className="h-4 w-4 animate-spin text-sky-400" />
                {analyzing ? "Analyse IA 3D en cours..." : "Chargement du dossier DICOM..."}
              </div>
            </div>
          )}
          {loadingInit ? (
            <div className="flex h-full items-center justify-center rounded-xl border border-pacs-border bg-pacs-panel text-xs text-slate-400">
              <Loader2 className="mr-2 h-4 w-4 animate-spin text-sky-400" />
              Connexion à la station NeuroHemo AI...
            </div>
          ) : activeCase ? (
            <DicomViewer
              patientCase={activeCase}
              sliceIndex={sliceIndex}
              focusTarget={focusTarget}
              onSliceChange={setSliceIndex}
            />
          ) : (
            <div className="flex h-full flex-col items-center justify-center gap-4 rounded-xl border border-dashed border-pacs-border bg-pacs-panel p-8 text-center">
              <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-sky-500/10 ring-1 ring-sky-500/30">
                <Database className="h-8 w-8 text-sky-400" />
              </div>
              <div className="max-w-md space-y-1.5">
                <h2 className="text-base font-bold text-white">
                  Prêt pour l&apos;analyse d&apos;imagerie AVC hémorragique
                </h2>
                <p className="text-xs leading-relaxed text-slate-400">
                  Importez une série hospitalière DICOM (<code>.dcm</code> ou <code>.zip</code>) de
                  Scanner cérébral (CT) ou d&apos;IRM (SWI, T2*, FLAIR, T1, DWI), ou générez immédiatement
                  3 séries DICOM cliniques de démonstration (IPH+IVH, SDH, IRM SWI).
                </p>
              </div>
              <div className="flex flex-wrap justify-center gap-2.5">
                <button
                  onClick={handleSeedDemo}
                  disabled={seedingDemo}
                  className="inline-flex items-center gap-2 rounded-lg bg-violet-500 px-4 py-2 text-xs font-semibold text-white hover:bg-violet-400 disabled:opacity-50"
                >
                  <FlaskConical className="h-4 w-4" />
                  {seedingDemo ? "Génération en cours..." : "Générer 3 séries DICOM de démo"}
                </button>
                <button
                  onClick={() => setUploadOpen(true)}
                  className="inline-flex items-center gap-2 rounded-lg border border-sky-500/40 bg-sky-500/15 px-4 py-2 text-xs font-semibold text-sky-200 hover:bg-sky-500/25"
                >
                  <FileUp className="h-4 w-4" />
                  Importer mes fichiers DICOM
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Right: Tabbed AI Morphometry & Clinical Report */}
        <section className="flex min-h-0 flex-col rounded-xl border border-pacs-border bg-pacs-panel overflow-hidden">
          <div className="grid grid-cols-2 border-b border-pacs-border bg-[#0c1220] p-1">
            <button
              onClick={() => setRightTab("analysis")}
              className={`flex items-center justify-center gap-1.5 rounded-lg py-2 text-xs font-semibold transition ${
                rightTab === "analysis"
                  ? "bg-sky-500/20 text-sky-300"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Activity className="h-3.5 w-3.5" />
              Analyse IA &amp; Mesures
            </button>
            <button
              onClick={() => setRightTab("report")}
              className={`flex items-center justify-center gap-1.5 rounded-lg py-2 text-xs font-semibold transition ${
                rightTab === "report"
                  ? "bg-sky-500/20 text-sky-300"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <FileText className="h-3.5 w-3.5" />
              Rapport &amp; Export
            </button>
          </div>

          <div className="flex-1 overflow-y-auto">
            {!activeCase ? (
              <div className="p-6 text-center text-xs text-slate-500">
                Sélectionnez ou importez un dossier DICOM pour consulter la quantification et le rapport clinique.
              </div>
            ) : rightTab === "analysis" ? (
              <AnalysisPanel
                patientCase={activeCase}
                currentSliceIndex={sliceIndex}
                analyzing={analyzing}
                onReanalyze={handleReanalyze}
                onUpdateClinical={handleUpdateClinical}
                onJumpToSlice={(idx, target) => {
                  setSliceIndex(Math.max(0, Math.min(activeCase.num_slices - 1, idx)));
                  setFocusTarget(target ?? null);
                }}
              />
            ) : (
              <ReportPanel
                patientCase={activeCase}
                capabilities={capabilities}
                regenerating={regeneratingReport}
                onRegenerate={handleRegenerateReport}
                onSaveNotes={handleSaveNotes}
              />
            )}
          </div>
        </section>
      </main>

      <UploadModal
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onUpload={handleUpload}
      />
      <GlossaryModal open={glossaryOpen} onClose={() => setGlossaryOpen(false)} />
    </div>
  );
}
