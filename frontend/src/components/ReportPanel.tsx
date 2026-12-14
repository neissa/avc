"use client";

import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  Download,
  FileJson,
  FileText,
  Save,
  Sparkles,
} from "lucide-react";
import { getJsonExportUrl, getPdfExportUrl } from "@/lib/api";
import type { PatientCaseDetail, SystemCapabilities } from "@/types/medical";

interface ReportPanelProps {
  patientCase: PatientCaseDetail;
  capabilities: SystemCapabilities | null;
  regenerating: boolean;
  onRegenerate: (provider: string) => Promise<void>;
  onSaveNotes: (notes: string) => Promise<void>;
}

const PROVIDER_LABELS: Record<string, string> = {
  auto: "Auto (LLM configuré ou local)",
  local_template: "Synthèse clinique locale (déterministe)",
  gemini: "Google Gemini API",
  openai: "OpenAI API",
  ollama: "Ollama (LLM local hors-ligne)",
};

export default function ReportPanel({
  patientCase,
  capabilities,
  regenerating,
  onRegenerate,
  onSaveNotes,
}: ReportPanelProps) {
  const report = patientCase.latest_report;
  const [selectedProvider, setSelectedProvider] = useState<string>("auto");
  const [notes, setNotes] = useState<string>(report?.clinician_notes || "");
  const [savingNotes, setSavingNotes] = useState(false);
  const [notesSavedToast, setNotesSavedToast] = useState(false);
  const [regenError, setRegenError] = useState<string | null>(null);

  useEffect(() => {
    setNotes(report?.clinician_notes || "");
  }, [patientCase.id, report?.id, report?.clinician_notes]);

  const handleSaveNotes = async () => {
    setSavingNotes(true);
    try {
      await onSaveNotes(notes);
      setNotesSavedToast(true);
      setTimeout(() => setNotesSavedToast(false), 2000);
    } finally {
      setSavingNotes(false);
    }
  };

  if (!report) {
    return (
      <div className="p-6 text-center text-xs text-slate-400">
        Lancez d&apos;abord l&apos;analyse IA pour générer le rapport clinique structuré.
      </div>
    );
  }

  const sections = [
    { title: "1. Technique", content: report.sections.technique },
    { title: "2. Résultats radiologiques", content: report.sections.resultats },
    { title: "3. Quantification & Morphométrie", content: report.sections.quantification },
    { title: "4. Conclusion", content: report.sections.conclusion },
    { title: "5. Points de vigilance & Recommandations", content: report.sections.recommandations },
  ];

  return (
    <div className="space-y-3 p-3">
      {/* Export Actions + LLM Provider Controls */}
      <div className="rounded-xl border border-pacs-border bg-pacs-card p-3 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="text-xs font-semibold text-slate-100">Synthèse clinique assistée</div>
            <div className="text-[10px] text-slate-400">
              Source : <span className="font-mono text-sky-300">{report.provider_used}</span> ({report.model_name})
            </div>
          </div>
          <div className="flex items-center gap-1.5">
            <a
              href={getPdfExportUrl(patientCase.id)}
              download
              className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-2.5 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-sky-400"
            >
              <Download className="h-3.5 w-3.5" />
              PDF
            </a>
            <a
              href={getJsonExportUrl(patientCase.id)}
              download
              className="inline-flex items-center gap-1.5 rounded-lg border border-pacs-border bg-pacs-panel px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-pacs-hover"
            >
              <FileJson className="h-3.5 w-3.5 text-amber-300" />
              JSON
            </a>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <select
            value={selectedProvider}
            onChange={(e) => setSelectedProvider(e.target.value)}
            className="flex-1 rounded-lg border border-pacs-border bg-pacs-bg px-2.5 py-1.5 text-xs text-slate-200 focus:border-sky-500 focus:outline-none"
          >
            {["auto", "local_template", "gemini", "openai", "ollama"].map((p) => (
              <option key={p} value={p}>
                {PROVIDER_LABELS[p] || p}
                {capabilities?.configured_llm_providers.includes(p) && p !== "local_template" && p !== "ollama"
                  ? " (clé active)"
                  : ""}
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={async () => {
              setRegenError(null);
              try {
                await onRegenerate(selectedProvider);
              } catch (err) {
                setRegenError(err instanceof Error ? err.message : "Erreur lors de la génération LLM.");
              }
            }}
            disabled={regenerating}
            className="inline-flex items-center gap-1.5 rounded-lg bg-violet-500/20 px-3 py-1.5 text-xs font-semibold text-violet-200 ring-1 ring-violet-500/40 transition hover:bg-violet-500/30 disabled:opacity-50"
          >
            <Sparkles className={`h-3.5 w-3.5 ${regenerating ? "animate-pulse" : ""}`} />
            {regenerating ? "Génération..." : "Régénérer"}
          </button>
        </div>

        {regenError && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2 text-[11px] text-rose-200">
            {regenError}
          </div>
        )}
      </div>

      {/* Structured Sections */}
      <div className="space-y-2">
        {sections.map((sec) => (
          <div key={sec.title} className="rounded-lg border border-pacs-border bg-[#0c1322] p-3">
            <h4 className="mb-1 flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wide text-sky-300">
              <FileText className="h-3 w-3" />
              {sec.title}
            </h4>
            <p className="whitespace-pre-line text-xs leading-relaxed text-slate-200">{sec.content}</p>
          </div>
        ))}
      </div>

      {/* Editable Clinician Notes (included in PDF & JSON exports) */}
      <div className="rounded-lg border border-pacs-border bg-pacs-card p-3 space-y-2">
        <div className="flex items-center justify-between">
          <label className="text-xs font-semibold text-slate-200">
            Annotations du médecin lecteur (incluses dans l&apos;export PDF)
          </label>
          <button
            type="button"
            onClick={handleSaveNotes}
            disabled={savingNotes}
            className="inline-flex items-center gap-1 rounded bg-emerald-500/20 px-2 py-1 text-[11px] font-semibold text-emerald-300 hover:bg-emerald-500/30 disabled:opacity-50"
          >
            <Save className="h-3 w-3" />
            {notesSavedToast ? "Enregistré ✓" : savingNotes ? "..." : "Enregistrer"}
          </button>
        </div>
        <textarea
          rows={3}
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          placeholder="Ajouter une corrélation clinique, une validation radiologique ou une conduite à tenir..."
          className="w-full rounded-lg border border-pacs-border bg-pacs-bg p-2 text-xs text-slate-200 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
        />
      </div>

      {/* Medical Disclaimer */}
      <div className="flex items-start gap-2 rounded-lg border border-amber-500/25 bg-amber-500/5 p-2.5 text-[10px] leading-relaxed text-amber-200/80">
        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
        <span>
          Outil d&apos;aide à l&apos;analyse et à la recherche non certifié dispositif médical (CE/FDA).
          Toute décision diagnostique ou thérapeutique relève exclusivement du médecin qualifié.
        </span>
      </div>
    </div>
  );
}
