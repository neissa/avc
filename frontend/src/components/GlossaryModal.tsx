"use client";

import React from "react";
import { BookOpen, X } from "lucide-react";

interface GlossaryModalProps {
  open: boolean;
  onClose: () => void;
}

const SECTIONS = [
  {
    title: "1. Sous-types d'hémorragies intracrâniennes aiguës",
    items: [
      {
        code: "IPH",
        color: "#ef4444",
        full: "Intraparenchymal Hemorrhage — Hémorragie intraparenchymateuse",
        desc: "Saignement directement à l'intérieur du tissu cérébral (profond : noyaux gris / capsulo-lenticulaire, ou lobaire : frontal, pariétal, occipital, temporal). Hyperdense (55–85 HU) au scanner CT ; hyposignal en susceptibilité (SWI/SWAN/T2*) à l'IRM.",
      },
      {
        code: "IVH",
        color: "#f97316",
        full: "Intraventricular Hemorrhage — Hémorragie intraventriculaire",
        desc: "Présence de sang dans les ventricules cérébraux (souvent par extension d'un hématome profond). Augmente le risque d'hydrocéphalie aiguë (+1 point au Score ICH).",
      },
      {
        code: "SAH",
        color: "#eab308",
        full: "Subarachnoid Hemorrhage — Hémorragie sous-arachnoïdienne (hémorragie méningée)",
        desc: "Sang dans les espaces sous-arachnoïdiens (sillons corticaux, citernes de la base). Souvent secondaire à une rupture d'anévrisme ou un traumatisme.",
      },
      {
        code: "SDH",
        color: "#a855f7",
        full: "Subdural Hematoma — Hématome sous-dural",
        desc: "Collection de sang entre la dure-mère et l'arachnoïde, typiquement en forme de croissant longeant la convexité hémisphérique (souvent par rupture de veines ponts).",
      },
      {
        code: "EDH",
        color: "#06b6d4",
        full: "Epidural Hematoma — Hématome épidural (extra-dural)",
        desc: "Collection de sang entre l'os du crâne et la dure-mère, de forme lenticulaire biconvexe (souvent artériel post-traumatique, urgence neurochirurgicale).",
      },
    ],
  },
  {
    title: "2. Anciens incidents & Séquelles chroniques (IRM)",
    items: [
      {
        code: "CMB",
        color: "#ec4899",
        full: "Cerebral Microbleed — Microsaignement cérébral chronique",
        desc: "Petit dépôt ponctuel rond d'hémosidérine (2 à 10 mm) visible en hyposignal marqué sur les séquences IRM de susceptibilité (SWI / SWAN / T2*). En localisation lobaire/corticale, évoque une angiopathie amyloïde cérébrale ; en profondeur, une microangiopathie hypertensive.",
      },
      {
        code: "cSS / CSS",
        color: "#14b8a6",
        full: "Cortical Superficial Siderosis — Hémosidérose corticale superficielle",
        desc: "Fin liseré curviligne d'hémosidérine déposé à la surface des sillons corticaux sur IRM SWI/SWAN/T2*, séquelle d'un saignement sous-arachnoïdien cortical ancien (marqueur majeur d'angiopathie amyloïde cérébrale selon les critères de Boston).",
      },
      {
        code: "CHRONIC_SCAR",
        color: "#6366f1",
        full: "Séquelle d'hématome ancien / Cavité à liseré d'hémosidérine",
        desc: "Cicatrice hémorragique ancienne (> 10 mm) avec résidu d'hémosidérine ou cavité encéphalomalacique sans œdème aigu.",
      },
      {
        code: "WMH",
        color: "#38bdf8",
        full: "White Matter Hyperintensities — Leucopathie vasculaire / Microangiopathie",
        desc: "Plages d'hypersignal de la substance blanche (périventriculaire ou profonde) visibles en IRM FLAIR, témoignant d'une atteinte chronique des petits vaisseaux. Quantifiées par l'échelle de Fazekas (grade 0 à 3).",
      },
    ],
  },
  {
    title: "3. Mesures, Scores & Paramètres d'imagerie",
    items: [
      {
        code: "HU",
        color: "#94a3b8",
        full: "Hounsfield Units — Unités Hounsfield (Scanner CT)",
        desc: "Échelle de densité radiologique : air ≈ -1000 HU, LCR ≈ 0–15 HU, cerveau normal ≈ 25–42 HU, sang aigu ≈ 55–85 HU, os > 300 HU.",
      },
      {
        code: "WW / WL",
        color: "#94a3b8",
        full: "Window Width / Window Level — Fenêtrage radiologique",
        desc: "Largeur (contraste) et niveau central (luminosité) de la fenêtre d'affichage. Exemple CT Cerveau : WW 80 / WL 40 ; Sang/AVC : WW 150 / WL 50 ; Sous-dural : WW 200 / WL 80.",
      },
      {
        code: "MLS",
        color: "#f59e0b",
        full: "Midline Shift — Déviation de la ligne médiane",
        desc: "Déplacement (en mm) des structures cérébrales médianes sous l'effet de masse d'un hématome. Un seuil ≥ 5 mm constitue un critère de gravité majeur.",
      },
      {
        code: "ABC/2",
        color: "#94a3b8",
        full: "Méthode de Kothari d'estimation du volume (mL)",
        desc: "Formule clinique standard : (A × B × C) / 2 en cm, où A est le grand axe sur la coupe maximale, B le diamètre perpendiculaire et C la hauteur crânio-caudale. Comparée au volume exact 3D voxel par voxel.",
      },
      {
        code: "Score ICH",
        color: "#fbbf24",
        full: "Score pronostique de Hemphill (0 à 6 points)",
        desc: "Additionne : Score de Glasgow (GCS 3–4 = +2, 5–12 = +1), Volume ≥ 30 mL (+1), présence d'IVH (+1), localisation infratentorielle (+1) et Âge ≥ 80 ans (+1).",
      },
      {
        code: "SWI / SWAN / T2*",
        color: "#a78bfa",
        full: "Séquences IRM de susceptibilité magnétique",
        desc: "Séquences les plus sensibles pour détecter le sang aigu (désoxyhémoglobine) et ancien (hémosidérine, microbleeds, hémosidérose). SWAN est l'appellation GE Healthcare équivalente à SWI (Siemens).",
      },
      {
        code: "FLAIR / DWI",
        color: "#a78bfa",
        full: "Fluid-Attenuated Inversion Recovery / Diffusion-Weighted Imaging",
        desc: "FLAIR supprime le signal du LCR pour révéler l'œdème périlésionnel et la leucopathie (WMH). DWI détecte les AVC ischémiques aigus (restriction de diffusion).",
      },
    ],
  },
];

export default function GlossaryModal({ open, onClose }: GlossaryModalProps) {
  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="flex max-h-[85vh] w-full max-w-2xl flex-col rounded-2xl border border-pacs-border bg-pacs-panel shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between border-b border-pacs-border px-5 py-3.5">
          <div className="flex items-center gap-2">
            <BookOpen className="h-5 w-5 text-sky-400" />
            <h2 className="text-sm font-bold text-white">Glossaire médical &amp; Abréviations NeuroHemo AI</h2>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 hover:bg-pacs-hover hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-5 space-y-5">
          {SECTIONS.map((sec) => (
            <div key={sec.title} className="space-y-2">
              <h3 className="text-xs font-bold uppercase tracking-wider text-sky-300">{sec.title}</h3>
              <div className="space-y-2">
                {sec.items.map((item) => (
                  <div
                    key={item.code}
                    className="rounded-lg border border-pacs-border bg-[#0b1120] p-3 space-y-1"
                  >
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className="inline-flex items-center gap-1.5 rounded px-1.5 py-0.5 font-mono text-xs font-bold text-white"
                        style={{ backgroundColor: `${item.color}30`, border: `1px solid ${item.color}80` }}
                      >
                        <span className="h-2 w-2 rounded-full" style={{ backgroundColor: item.color }} />
                        {item.code}
                      </span>
                      <span className="text-xs font-semibold text-slate-100">{item.full}</span>
                    </div>
                    <p className="text-[11px] leading-relaxed text-slate-300">{item.desc}</p>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
