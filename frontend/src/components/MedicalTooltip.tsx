"use client";

import React, { useState } from "react";
import { HelpCircle } from "lucide-react";

export const MEDICAL_TOOLTIPS: Record<string, { title: string; body: string }> = {
  IPH: {
    title: "IPH — Hémorragie intraparenchymateuse",
    body: "Saignement directement dans le tissu cérébral (profond ou lobaire). Hyperdense (55–85 HU) au CT ; hyposignal en susceptibilité (SWI/SWAN/T2*) à l'IRM.",
  },
  IVH: {
    title: "IVH — Hémorragie intraventriculaire",
    body: "Présence de sang dans les ventricules cérébraux. Augmente le risque d'hydrocéphalie aiguë (+1 pt au Score ICH).",
  },
  SAH: {
    title: "SAH — Hémorragie sous-arachnoïdienne",
    body: "Sang dans les espaces sous-arachnoïdiens (sillons corticaux, citernes de la base), souvent lié à un anévrisme ou un traumatisme.",
  },
  SDH: {
    title: "SDH — Hématome sous-dural",
    body: "Collection sanguine en forme de croissant entre la dure-mère et l'arachnoïde le long de la paroi interne du crâne.",
  },
  EDH: {
    title: "EDH — Hématome épidural (extra-dural)",
    body: "Collection biconvexe (lenticulaire) entre l'os du crâne et la dure-mère, souvent artérielle post-traumatique.",
  },
  CMB: {
    title: "CMB — Microsaignement cérébral (Microbleed)",
    body: "Dépôt ponctuel chronique d'hémosidérine (2–10 mm) visible en noir sur IRM SWI/SWAN/T2*. Marqueur d'angiopathie amyloïde (lobaire) ou microangiopathie (profond).",
  },
  CSS: {
    title: "cSS — Hémosidérose corticale superficielle",
    body: "Fin liseré curviligne d'hémosidérine sur les sillons corticaux (SWI/SWAN/T2*), séquelle d'un saignement cortical ancien (critères de Boston).",
  },
  cSS: {
    title: "cSS — Hémosidérose corticale superficielle",
    body: "Fin liseré curviligne d'hémosidérine sur les sillons corticaux (SWI/SWAN/T2*), séquelle d'un saignement cortical ancien (critères de Boston).",
  },
  CHRONIC_SCAR: {
    title: "Séquelle d'hématome ancien",
    body: "Cicatrice hémorragique chronique (> 10 mm) à résidu d'hémosidérine ou cavité ancienne sans œdème aigu.",
  },
  Séquelle: {
    title: "Séquelle d'hématome ancien",
    body: "Cicatrice hémorragique chronique (> 10 mm) à résidu d'hémosidérine ou cavité ancienne sans œdème aigu.",
  },
  WMH: {
    title: "WMH — Leucopathie vasculaire (Microangiopathie)",
    body: "Hypersignaux de substance blanche en IRM FLAIR (périventriculaires ou profonds) traduisant une atteinte chronique des petits vaisseaux (grade Fazekas 0–3).",
  },
  Fazekas: {
    title: "Score de Fazekas (1987) — 0 à 3 (Total 0 à 6)",
    body: "Évalue la sévérité de la leucopathie vasculaire sur IRM FLAIR selon 2 compartiments : périventriculaire (PVWMH 0–3) et substance blanche profonde (DWMH 0–3). Grade global = max(PVWMH, DWMH).",
  },
  PVWMH: {
    title: "PVWMH — Substance blanche périventriculaire (0–3)",
    body: "0: absent • 1: coiffes polaires / fin liseré • 2: halo lisse (3–10 mm) • 3: hypersignaux irréguliers confluents s'étendant en profondeur.",
  },
  DWMH: {
    title: "DWMH — Substance blanche profonde (0–3)",
    body: "0: absent • 1: foyers ponctiformes isolés • 2: début de confluence • 3: larges plages confluentes de microangiopathie.",
  },
  HU: {
    title: "HU — Unités Hounsfield (Scanner CT)",
    body: "Densité radiologique : air ≈ -1000, LCR ≈ 0–15, cerveau normal ≈ 25–42, sang aigu ≈ 55–85, os > 300 HU.",
  },
  WW: {
    title: "WW — Window Width (Largeur de fenêtre)",
    body: "Règle le contraste de l'image DICOM : plus WW est étroit (ex. 80 HU), plus le contraste cérébral est accentué.",
  },
  WL: {
    title: "WL — Window Level (Niveau de fenêtre)",
    body: "Règle la luminosité centrale de l'affichage (ex. 40 HU pour centrer sur le parenchyme cérébral).",
  },
  MLS: {
    title: "MLS — Déviation de la ligne médiane",
    body: "Déplacement (en mm) des structures médianes dû à l'effet de masse. Seuil d'alerte neurochirurgicale ≥ 5 mm.",
  },
  "ABC/2": {
    title: "Méthode ABC/2 (Kothari)",
    body: "Estimation clinique rapide du volume en mL : (A × B × C) / 2 en cm (grand axe A, axe perpendiculaire B, hauteur C), comparée au volume 3D exact.",
  },
  ICH: {
    title: "Score ICH (Hemphill, 0 à 6)",
    body: "Score pronostique : GCS (3–4: +2, 5–12: +1), Volume ≥ 30 mL (+1), IVH (+1), Infratentoriel (+1), Âge ≥ 80 ans (+1).",
  },
  GCS: {
    title: "GCS — Score de Glasgow (3 à 15)",
    body: "Évalue l'état de conscience (15 = normal, ≤ 8 = coma). Influence directement le Score ICH.",
  },
  SWI: {
    title: "SWI / SWAN — Susceptibilité magnétique",
    body: "Séquence IRM ultra-sensible au sang aigu (désoxyhémoglobine) et ancien (microbleeds CMB, hémosidérose cSS).",
  },
  "T2*": {
    title: "T2* — Écho de gradient (susceptibilité)",
    body: "Séquence IRM mettant en évidence les produits de dégradation du sang en hyposignal marqué.",
  },
  FLAIR: {
    title: "FLAIR — Fluid-Attenuated Inversion Recovery",
    body: "Séquence IRM supprimant le signal du LCR pour révéler l'œdème périlésionnel et la leucopathie vasculaire (WMH).",
  },
  DWI: {
    title: "DWI — Imagerie de diffusion",
    body: "Séquence IRM détectant très précocement les AVC ischémiques aigus.",
  },
  CT: {
    title: "Scanner CT (Tomodensitométrie)",
    body: "Examen de référence en urgence AVC pour détecter rapidement une hémorragie aiguë (hyperdensité 55–85 HU).",
  },
  MR: {
    title: "IRM Cérébrale",
    body: "Imagerie par résonance magnétique haute sensibilité pour les hémorragies aiguës, anciens saignements (CMB, cSS) et leucopathie (WMH).",
  },
};

interface MedicalTooltipProps {
  term: string;
  children?: React.ReactNode;
  showIcon?: boolean;
  align?: "left" | "center" | "right";
  position?: "top" | "bottom";
  className?: string;
}

export default function MedicalTooltip({
  term,
  children,
  showIcon = false,
  align = "center",
  position = "top",
  className = "",
}: MedicalTooltipProps) {
  const [open, setOpen] = useState(false);
  const info = MEDICAL_TOOLTIPS[term];

  if (!info) {
    return <span className={className}>{children ?? term}</span>;
  }

  const alignCls =
    align === "left"
      ? "left-0"
      : align === "right"
        ? "right-0"
        : "left-1/2 -translate-x-1/2";

  const posCls = position === "bottom" ? "top-full mt-1.5" : "bottom-full mb-1.5";

  return (
    <span
      className={`relative inline-flex items-center gap-1 ${className}`}
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
      title={`${info.title} : ${info.body}`}
    >
      <span className="inline-flex items-center gap-0.5 border-b border-dotted border-slate-500/70 cursor-help">
        {children ?? term}
        {showIcon && <HelpCircle className="h-3 w-3 text-slate-400" />}
      </span>

      {open && (
        <span
          role="tooltip"
          className={`pointer-events-none absolute z-50 w-60 rounded-lg border border-sky-500/40 bg-[#0b1324] p-2.5 text-left shadow-2xl shadow-black/80 ${alignCls} ${posCls}`}
        >
          <span className="block text-[11px] font-bold text-sky-300 leading-snug">
            {info.title}
          </span>
          <span className="mt-1 block text-[10px] font-normal leading-relaxed text-slate-200 whitespace-normal">
            {info.body}
          </span>
        </span>
      )}
    </span>
  );
}
