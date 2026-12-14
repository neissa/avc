"use client";

import React, { useEffect, useRef, useState } from "react";
import { CheckCircle2, FileUp, FolderOpen, Loader2, ShieldCheck, UploadCloud, X } from "lucide-react";

export interface UploadProgressInfo {
  loaded: number;
  total: number;
  percent: number;
  phase: "uploading" | "processing";
}

interface UploadModalProps {
  open: boolean;
  onClose: () => void;
  onUpload: (params: {
    files: File[];
    clinicalLabel: string;
    patientAgeYears?: number | null;
    patientSex?: string;
    glasgowComaScale: number;
    onProgress?: (info: UploadProgressInfo) => void;
  }) => Promise<void>;
}

function formatMB(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} Mo`;
}

export default function UploadModal({ open, onClose, onUpload }: UploadModalProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [clinicalLabel, setClinicalLabel] = useState("");
  const [age, setAge] = useState("");
  const [sex, setSex] = useState("O");
  const [gcs, setGcs] = useState(13);
  const [submitting, setSubmitting] = useState(false);
  const [progress, setProgress] = useState<UploadProgressInfo | null>(null);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);

  useEffect(() => {
    if (!submitting) {
      setElapsedSec(0);
      return;
    }
    const id = window.setInterval(() => setElapsedSec((s) => s + 1), 1000);
    return () => window.clearInterval(id);
  }, [submitting]);

  if (!open) return null;

  const totalBytes = files.reduce((acc, f) => acc + f.size, 0);

  const handleFilesSelected = (fileList: FileList | null) => {
    if (!fileList) return;
    setFiles(Array.from(fileList));
    setError(null);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (files.length === 0) {
      setError("Veuillez sélectionner au moins un fichier DICOM (.dcm) ou une archive .zip.");
      return;
    }
    setSubmitting(true);
    setProgress({ loaded: 0, total: totalBytes || 1, percent: 0, phase: "uploading" });
    setError(null);
    try {
      await onUpload({
        files,
        clinicalLabel: clinicalLabel.trim() || "Série DICOM importée",
        patientAgeYears: age.trim() ? Number(age) : null,
        patientSex: sex,
        glasgowComaScale: gcs,
        onProgress: (info) => setProgress(info),
      });
      setFiles([]);
      setClinicalLabel("");
      setAge("");
      setProgress(null);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erreur lors de l'import DICOM.");
    } finally {
      setSubmitting(false);
    }
  };

  // Visual stage progression during server-side processing
  const isProcessing = submitting && progress?.phase === "processing";
  const processingStep = !isProcessing ? 0 : elapsedSec < 3 ? 1 : elapsedSec < 7 ? 2 : 3;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="w-full max-w-lg rounded-2xl border border-pacs-border bg-pacs-panel shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between border-b border-pacs-border px-5 py-3.5">
          <div className="flex items-center gap-2">
            <FileUp className="h-5 w-5 text-sky-400" />
            <h2 className="text-sm font-bold text-white">Importer une série DICOM (Scanner CT / IRM)</h2>
          </div>
          <button
            onClick={onClose}
            disabled={submitting}
            className="rounded-lg p-1 text-slate-400 hover:bg-pacs-hover hover:text-white disabled:opacity-40"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4 p-5">
          {submitting ? (
            /* Rich live loading & progress view */
            <div className="space-y-4 py-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <Loader2 className="h-5 w-5 animate-spin text-sky-400" />
                  <div>
                    <div className="text-sm font-semibold text-white">
                      {isProcessing
                        ? "Analyse IA & Anonymisation en cours..."
                        : "Envoi de la série DICOM vers le serveur..."}
                    </div>
                    <div className="text-[11px] text-slate-400">
                      {files.length} fichier{files.length > 1 ? "s" : ""} ({formatMB(totalBytes)}) •{" "}
                      Temps écoulé : <span className="font-mono text-sky-300">{elapsedSec}s</span>
                    </div>
                  </div>
                </div>
                <span className="font-mono text-sm font-bold text-sky-300">
                  {isProcessing ? "IA" : `${progress?.percent ?? 0}%`}
                </span>
              </div>

              {/* Progress bar */}
              <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-900 ring-1 ring-pacs-border">
                {isProcessing ? (
                  <div className="h-full w-full animate-pulse bg-gradient-to-r from-sky-500 via-violet-500 to-rose-500" />
                ) : (
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-sky-500 to-cyan-400 transition-all duration-150"
                    style={{ width: `${Math.max(4, progress?.percent ?? 0)}%` }}
                  />
                )}
              </div>

              {/* Multi-stage checklist */}
              <div className="space-y-2 rounded-xl border border-pacs-border bg-[#0a0f1c] p-3.5 text-xs">
                {[
                  {
                    label: "Transfert sécurisé des fichiers DICOM",
                    done: isProcessing,
                    active: !isProcessing,
                  },
                  {
                    label: "Décompression 16-bit & anonymisation HIPAA / RGPD",
                    done: processingStep > 1,
                    active: processingStep === 1,
                  },
                  {
                    label: "Segmentation 3D, volumétrie (mL) & ligne médiane (MLS)",
                    done: processingStep > 2,
                    active: processingStep === 2,
                  },
                  {
                    label: "Classification IPH/IVH/SAH/SDH/EDH & synthèse clinique",
                    done: false,
                    active: processingStep >= 3,
                  },
                ].map((stage) => (
                  <div key={stage.label} className="flex items-center gap-2.5">
                    {stage.done ? (
                      <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                    ) : stage.active ? (
                      <Loader2 className="h-4 w-4 shrink-0 animate-spin text-sky-400" />
                    ) : (
                      <span className="h-4 w-4 shrink-0 rounded-full border border-slate-700" />
                    )}
                    <span
                      className={
                        stage.done
                          ? "text-emerald-300"
                          : stage.active
                            ? "font-medium text-white"
                            : "text-slate-500"
                      }
                    >
                      {stage.label}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <>
              {/* Dropzone */}
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragOver(false);
                  handleFilesSelected(e.dataTransfer.files);
                }}
                onClick={() => inputRef.current?.click()}
                className={`cursor-pointer rounded-xl border-2 border-dashed p-6 text-center transition ${
                  dragOver
                    ? "border-sky-400 bg-sky-500/10"
                    : "border-pacs-border bg-[#0a0f1c] hover:border-sky-500/60"
                }`}
              >
                <input
                  ref={inputRef}
                  type="file"
                  multiple
                  accept=".dcm,.dicom,.zip,application/dicom,application/zip"
                  onChange={(e) => handleFilesSelected(e.target.files)}
                  className="hidden"
                />
                <input
                  ref={folderInputRef}
                  type="file"
                  multiple
                  webkitdirectory=""
                  onChange={(e) => handleFilesSelected(e.target.files)}
                  className="hidden"
                />
                <UploadCloud className="mx-auto h-9 w-9 text-sky-400" />
                <p className="mt-2 text-xs font-medium text-slate-200">
                  Glissez-déposez vos coupes <code className="text-sky-300">.dcm</code>, une archive{" "}
                  <code className="text-sky-300">.zip</code> ou choisissez un dossier d&apos;examen PACS
                </p>
                <p className="mt-1 text-[11px] text-slate-400">
                  Sélection automatique prioritaire : Scanner cerveau sans injection (CT) &amp; IRM (SWI, T2*, FLAIR, DWI)
                </p>
                <div className="mt-3 flex flex-wrap items-center justify-center gap-2">
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      folderInputRef.current?.click();
                    }}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-semibold text-sky-200 hover:bg-sky-500/25"
                  >
                    <FolderOpen className="h-3.5 w-3.5" />
                    Choisir un dossier DICOM complet
                  </button>
                </div>
                {files.length > 0 && (
                  <div className="mt-3 inline-flex items-center gap-1.5 rounded-full bg-sky-500/20 px-3 py-1 text-xs font-semibold text-sky-200">
                    {files.length} fichier{files.length > 1 ? "s" : ""} sélectionné{files.length > 1 ? "s" : ""} ({formatMB(totalBytes)})
                  </div>
                )}
              </div>

              {/* Optional clinical context */}
              <div className="space-y-3">
                <label className="block space-y-1">
                  <span className="text-xs font-medium text-slate-300">Libellé du cas (anonymisé)</span>
                  <input
                    type="text"
                    value={clinicalLabel}
                    onChange={(e) => setClinicalLabel(e.target.value)}
                    placeholder="ex. TDM Urgence — Suspicion hématome profond"
                    className="w-full rounded-lg border border-pacs-border bg-pacs-bg px-3 py-2 text-xs text-white placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
                  />
                </label>

                <div className="grid grid-cols-3 gap-2.5">
                  <label className="space-y-1">
                    <span className="text-[11px] text-slate-400">Score Glasgow (GCS)</span>
                    <input
                      type="number"
                      min={3}
                      max={15}
                      value={gcs}
                      onChange={(e) => setGcs(Math.max(3, Math.min(15, Number(e.target.value) || 3)))}
                      className="w-full rounded-lg border border-pacs-border bg-pacs-bg px-2.5 py-1.5 font-mono text-xs text-white focus:border-sky-500 focus:outline-none"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-[11px] text-slate-400">Âge (optionnel)</span>
                    <input
                      type="number"
                      min={0}
                      max={120}
                      value={age}
                      onChange={(e) => setAge(e.target.value)}
                      placeholder="Auto DICOM"
                      className="w-full rounded-lg border border-pacs-border bg-pacs-bg px-2.5 py-1.5 font-mono text-xs text-white focus:border-sky-500 focus:outline-none"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-[11px] text-slate-400">Sexe</span>
                    <select
                      value={sex}
                      onChange={(e) => setSex(e.target.value)}
                      className="w-full rounded-lg border border-pacs-border bg-pacs-bg px-2.5 py-1.5 text-xs text-white focus:border-sky-500 focus:outline-none"
                    >
                      <option value="O">Auto / NC</option>
                      <option value="M">M</option>
                      <option value="F">F</option>
                    </select>
                  </label>
                </div>
              </div>

              {/* Anonymization Notice */}
              <div className="flex items-start gap-2 rounded-lg border border-emerald-500/25 bg-emerald-500/5 p-2.5 text-[11px] text-emerald-200/90">
                <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
                <span>
                  <strong>Anonymisation automatique à l&apos;import :</strong> les balises identifiantes
                  (PatientName, PatientID, date de naissance, hôpital, médecin prescripteur, balises privées)
                  sont purgées et les UIDs DICOM sont régénérés avant stockage.
                </span>
              </div>
            </>
          )}

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-200">
              {error}
            </div>
          )}

          {!submitting && (
            <div className="flex justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={onClose}
                className="rounded-lg border border-pacs-border px-4 py-2 text-xs font-medium text-slate-300 hover:bg-pacs-hover"
              >
                Annuler
              </button>
              <button
                type="submit"
                className="inline-flex items-center gap-2 rounded-lg bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400"
              >
                Importer, Anonymiser &amp; Analyser
              </button>
            </div>
          )}
        </form>
      </div>
    </div>
  );
}
