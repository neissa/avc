"use client";

import React, { useMemo, useState } from "react";
import { AlertTriangle, CheckCircle2, Search, ShieldCheck, Trash2, Layers } from "lucide-react";
import type { PatientCaseSummary } from "@/types/medical";
import { MEDICAL_TOOLTIPS } from "@/components/MedicalTooltip";

interface SidebarCasesProps {
  cases: PatientCaseSummary[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  onDelete: (id: string) => void;
}

export default function SidebarCases({ cases, selectedId, onSelect, onDelete }: SidebarCasesProps) {
  const [query, setQuery] = useState("");
  const [modalityFilter, setModalityFilter] = useState<"ALL" | "CT" | "MR">("ALL");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return cases.filter((c) => {
      if (modalityFilter !== "ALL" && c.modality !== modalityFilter) return false;
      if (!q) return true;
      return (
        c.anonymous_code.toLowerCase().includes(q) ||
        c.clinical_label.toLowerCase().includes(q) ||
        (c.primary_subtype || "").toLowerCase().includes(q)
      );
    });
  }, [cases, query, modalityFilter]);

  return (
    <aside className="flex h-full flex-col rounded-xl border border-pacs-border bg-pacs-panel overflow-hidden">
      <div className="border-b border-pacs-border p-3 space-y-2.5">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Dossiers anonymisés ({cases.length})
          </h2>
          <span className="inline-flex items-center gap-1 rounded bg-emerald-500/10 px-1.5 py-0.5 text-[10px] font-medium text-emerald-300">
            <ShieldCheck className="h-3 w-3" />
            RGPD
          </span>
        </div>

        <div className="relative">
          <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Rechercher code, sous-type..."
            className="w-full rounded-lg border border-pacs-border bg-[#0a0f1c] py-1.5 pl-8 pr-2.5 text-xs text-slate-200 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
          />
        </div>

        <div className="grid grid-cols-3 gap-1 rounded-lg bg-[#0a0f1c] p-1 text-[11px]">
          {(["ALL", "CT", "MR"] as const).map((m) => (
            <button
              key={m}
              onClick={() => setModalityFilter(m)}
              className={`rounded-md py-1 font-medium transition ${
                modalityFilter === m
                  ? "bg-sky-500/20 text-sky-300"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {m === "ALL" ? "Tous" : m === "CT" ? "Scanner CT" : "IRM"}
            </button>
          ))}
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-2 space-y-1.5">
        {filtered.length === 0 ? (
          <div className="rounded-lg border border-dashed border-pacs-border p-6 text-center text-xs text-slate-500">
            Aucun dossier DICOM trouvé. Importez une série <code>.dcm</code> ou chargez les cas de démonstration.
          </div>
        ) : (
          filtered.map((c) => {
            const active = c.id === selectedId;
            const positive = c.hemorrhage_detected === true;
            return (
              <div
                key={c.id}
                onClick={() => onSelect(c.id)}
                className={`group relative cursor-pointer rounded-lg border p-2.5 transition ${
                  active
                    ? "border-sky-500/60 bg-sky-500/10 shadow-md shadow-sky-950/30"
                    : "border-pacs-border/70 bg-pacs-card/60 hover:border-slate-600 hover:bg-pacs-hover/70"
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span
                        title={
                          c.modality === "CT"
                            ? `${MEDICAL_TOOLTIPS.CT.title} : ${MEDICAL_TOOLTIPS.CT.body}`
                            : `${(MEDICAL_TOOLTIPS[c.mri_sequence || "MR"] || MEDICAL_TOOLTIPS.MR).title} : ${(MEDICAL_TOOLTIPS[c.mri_sequence || "MR"] || MEDICAL_TOOLTIPS.MR).body}`
                        }
                        className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-bold ${
                          c.modality === "CT"
                            ? "bg-sky-500/20 text-sky-300"
                            : "bg-violet-500/20 text-violet-300"
                        }`}
                      >
                        {c.modality === "CT" ? "CT" : `IRM ${c.mri_sequence || ""}`}
                      </span>
                      <span className="truncate font-mono text-[11px] text-slate-300">
                        {c.anonymous_code}
                      </span>
                    </div>
                    <p className="mt-1 line-clamp-2 text-xs font-medium text-slate-100">
                      {c.clinical_label}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDelete(c.id);
                    }}
                    title="Supprimer le dossier"
                    className="rounded p-1 text-slate-500 opacity-0 transition hover:bg-rose-500/20 hover:text-rose-300 group-hover:opacity-100"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>

                <div className="mt-2 flex flex-wrap items-center justify-between gap-1.5 text-[11px]">
                  {c.hemorrhage_detected === null ? (
                    <span className="text-slate-400">En attente d&apos;analyse</span>
                  ) : positive ? (
                    <span
                      title={
                        c.primary_subtype && MEDICAL_TOOLTIPS[c.primary_subtype]
                          ? `${MEDICAL_TOOLTIPS[c.primary_subtype].title} : ${MEDICAL_TOOLTIPS[c.primary_subtype].body}`
                          : undefined
                      }
                      className="inline-flex items-center gap-1 rounded bg-rose-500/20 px-1.5 py-0.5 font-semibold text-rose-300"
                    >
                      <AlertTriangle className="h-3 w-3" />
                      {c.primary_subtype} • {(c.volume_ml ?? 0).toFixed(1)} mL
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 rounded bg-emerald-500/15 px-1.5 py-0.5 font-medium text-emerald-300">
                      <CheckCircle2 className="h-3 w-3" />
                      Négatif
                    </span>
                  )}

                  <div className="flex items-center gap-1.5 text-slate-400">
                    {c.ich_score !== null && positive && (
                      <span
                        title={`${MEDICAL_TOOLTIPS.ICH.title} : ${MEDICAL_TOOLTIPS.ICH.body}`}
                        className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-amber-300"
                      >
                        ICH {c.ich_score}/6
                      </span>
                    )}
                    <span className="inline-flex items-center gap-0.5 text-[10px]">
                      <Layers className="h-3 w-3" />
                      {c.num_slices}
                    </span>
                  </div>
                </div>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
}
