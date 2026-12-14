"""Service de synthèse clinique structurée par LLM (Gemini / OpenAI / Ollama) avec repli déterministe local."""

from __future__ import annotations

import json
import logging
import re
import httpx

from app.config import Settings

logger = logging.getLogger("neurohemo.llm")


def _fresh_settings() -> Settings:
    """Reload .env on demand so updating GEMINI_API_KEY / GEMINI_MODEL takes effect without restarting uvicorn."""
    return Settings()


CLINICAL_DISCLAIMER = (
    "Avertissement : Cette analyse est générée par un outil logiciel d'aide à la décision et de recherche "
    "(NeuroHemo AI) non certifié dispositif médical (CE/FDA). L'interprétation diagnostique et la prise "
    "en charge thérapeutique relèvent exclusivement du médecin radiologue et du clinicien responsable."
)


def get_configured_llm_providers() -> list[str]:
    cfg = _fresh_settings()
    providers = ["local_template"]
    if cfg.gemini_api_key.strip():
        providers.insert(0, "gemini")
    if cfg.openai_api_key.strip():
        providers.insert(0, "openai")
    providers.append("ollama")
    return providers


def _format_markdown(sections: dict[str, str], case_info: dict, analysis: dict) -> str:
    modality_lbl = (
        "Scanner cérébral (TDM sans injection)"
        if case_info["modality"] == "CT"
        else f"IRM cérébrale (séquence {case_info.get('mri_sequence') or 'standard'})"
    )
    return (
        f"# Compte-rendu d'analyse — AVC Hémorragique\n\n"
        f"**Identifiant anonymisé :** `{case_info['anonymous_code']}`  \n"
        f"**Modalité :** {modality_lbl}  \n"
        f"**Détection IA :** {'Hémorragie détectée' if analysis['hemorrhage_detected'] else 'Absence d’hémorragie caractérisée'} "
        f"(confiance {round(analysis['confidence_score'] * 100)}%)\n\n"
        f"## 1. Technique\n{sections['technique']}\n\n"
        f"## 2. Résultats radiologiques\n{sections['resultats']}\n\n"
        f"## 3. Quantification & Morphométrie\n{sections['quantification']}\n\n"
        f"## 4. Conclusion\n{sections['conclusion']}\n\n"
        f"## 5. Points de vigilance & Recommandations\n{sections['recommandations']}\n\n"
        f"---\n*{CLINICAL_DISCLAIMER}*\n"
    )


def _build_local_template_sections(case_info: dict, analysis: dict) -> dict[str, str]:
    modality = case_info["modality"]
    mri_seq = case_info.get("mri_sequence") or "non précisée"
    num_slices = case_info["num_slices"]
    thickness = case_info["slice_thickness_mm"]

    if modality == "CT":
        technique = (
            f"Acquisition tomodensitométrique (TDM) cérébrale axiale de {num_slices} coupes "
            f"(épaisseur nominale {thickness:.1f} mm, série « {case_info.get('series_description') or 'Axial Cerveau'} »), "
            f"analysée en unités Hounsfield calibrées avec fenêtrage multi-canal (cerveau, sang, sous-dural)."
        )
    else:
        technique = (
            f"Acquisition IRM cérébrale axiale en séquence {mri_seq} de {num_slices} coupes "
            f"(épaisseur nominale {thickness:.1f} mm, série « {case_info.get('series_description') or mri_seq} »), "
            f"analysée après normalisation d'intensité intraparenchymateuse."
        )

    chronic_findings = analysis.get("chronic_findings") or []
    fazekas = analysis.get("fazekas_score") or None
    fazekas_line = (
        f"\n- **Score de Fazekas (leucopathie FLAIR)** : Grade **{fazekas['global_grade']}/3** "
        f"(PVWMH {fazekas['pvwmh_grade']}/3 [{fazekas['pvwmh_volume_ml']:.1f} mL], "
        f"DWMH {fazekas['dwmh_grade']}/3 [{fazekas['dwmh_volume_ml']:.1f} mL], total {fazekas['total_score']}/6 — "
        f"prédominance {fazekas['dominant_compartment']})."
        if fazekas and fazekas.get("available")
        else ""
    )
    chronic_summary_lines = [
        f"- {cf['label_fr']} ({cf['code']}) — {cf['location_fr']}, Ø {cf['diameter_mm']:.1f} mm "
        f"(coupe #{cf['peak_slice_index'] + 1})"
        for cf in chronic_findings
    ]
    has_cmb_or_css = any(cf["code"] in ("CMB", "CSS") for cf in chronic_findings)

    if not analysis["hemorrhage_detected"]:
        chronic_res = (
            "\n\n**Anciens incidents / séquelles chroniques détectés sur IRM :**\n" + "\n".join(chronic_summary_lines)
            if chronic_findings
            else ""
        )
        chronic_concl = (
            f" Présence toutefois de {len(chronic_findings)} marqueur(s) d'incident(s) ancien(s) / chronique(s) sur IRM "
            f"({', '.join(sorted({cf['code'] for cf in chronic_findings}))})."
            if chronic_findings
            else ""
        )
        chronic_rec = (
            "\n- Contrôle IRM évolutif (T2*/SWI et FLAIR) recommandé devant les marqueurs hémorragiques chroniques "
            "(microbleeds / hémosidérose corticale / microangiopathie)."
            if chronic_findings
            else ""
        )
        return {
            "technique": technique,
            "resultats": (
                "Absence de foyer hémorragique aigu intraparenchymateux, intraventriculaire, sous-arachnoïdien, "
                "sous-dural ou épidural spontanément caractérisé sur la série analysée. "
                "Les structures médianes apparaissent centrées sans effet de masse significatif mesuré."
                + chronic_res
            ),
            "quantification": (
                "Volume hémorragique aigu estimé : 0,0 mL. Déviation de la ligne médiane : < 1,0 mm. "
                f"Marqueurs chroniques IRM détectés : {len(chronic_findings)}. "
                "Score ICH (Hemphill) : non applicable (0/6)."
                + fazekas_line
            ),
            "conclusion": (
                "Examen sans argument automatisé en faveur d'une hémorragie intracrânienne aiguë."
                + chronic_concl
                + " À corréler impérativement à la relecture radiologique complète et au contexte clinique."
            ),
            "recommandations": (
                "- Vérifier les zones à risque de faux négatifs (fosse postérieure, citernes de la base, "
                "petites hémorragies sous-arachnoïdiennes ou lésions isochrones).\n"
                "- En cas de déficit neurologique focal persistant, discuter un complément IRM (DWI/FLAIR/T2*) ou angio-TDM."
                + chronic_rec
            ),
        }

    present_subtypes = [s for s in analysis["subtypes"] if s["present"]]
    subtype_str = ", ".join(
        f"{s['label_fr']} ({s['code']}, p={round(s['probability'] * 100)}%, {s['volume_ml']:.1f} mL)"
        for s in present_subtypes
    )
    mls = analysis["midline_shift_mm"]
    mls_dir_map = {
        "left_to_right": "de la gauche vers la droite",
        "right_to_left": "de la droite vers la gauche",
        "none": "sans déviation significative",
    }
    mls_dir_txt = mls_dir_map.get(analysis["midline_shift_direction"], "")

    if modality == "CT":
        signal_desc = (
            f"hyperdensité spontanée compatible avec du sang aigu/subaigu "
            f"(densité moyenne {analysis.get('mean_hu') or 0:.1f} HU, pic à {analysis.get('max_hu') or 0:.1f} HU)"
        )
    else:
        ratio = analysis.get("signal_ratio") or 0.0
        if mri_seq in ("SWI", "T2*"):
            signal_desc = (
                f"hyposignal marqué en susceptibilité magnétique (artefact de blooming {mri_seq}, "
                f"ratio signal lésion/parenchyme = {ratio:.2f}) évocateur de produits de dégradation de l'hémoglobine"
            )
        else:
            signal_desc = (
                f"anomalie de signal parenchymateuse en séquence {mri_seq} "
                f"(ratio signal lésion/parenchyme = {ratio:.2f}) compatible avec un foyer hémorragique"
            )

    ivh_clause = (
        "Présence d'une contamination hémorragique intraventriculaire associée (IVH). "
        if analysis["ivh_present"]
        else "Absence d'inondation intraventriculaire caractérisée. "
    )
    mls_clause = (
        f"Effet de masse avec déviation de la ligne médiane estimée à {mls:.1f} mm {mls_dir_txt}."
        if mls >= 1.5
        else "Absence de déviation significative des structures médianes (< 1,5 mm)."
    )

    chronic_clause = (
        "\n\n**Anciens incidents & marqueurs chroniques associés (IRM) :**\n" + "\n".join(chronic_summary_lines)
        if chronic_findings
        else ""
    )
    resultats = (
        f"Mise en évidence d'une {signal_desc}, localisée en région **{analysis['location_region']}** "
        f"(étage {'infratentoriel / fosse postérieure' if analysis['infratentorial'] else 'sus-tentoriel'}, "
        f"coupe clé n°{analysis['key_slice_index'] + 1}/{num_slices}). "
        f"Sous-types identifiés : {subtype_str}. {ivh_clause}{mls_clause}"
        + chronic_clause
    )

    dims = analysis["max_diameters_mm"]
    ich = analysis["ich_score"]
    mort = analysis["estimated_30d_mortality_pct"]
    quantification = (
        f"- **Volume hémorragique exact (segmentation 3D)** : {analysis['volume_ml']:.2f} mL\n"
        f"- **Volume estimé méthode ABC/2 (Kothari)** : {analysis['volume_abc2_ml']:.2f} mL "
        f"(axes A={dims['a_mm']:.1f} mm × B={dims['b_mm']:.1f} mm × C={dims['c_mm']:.1f} mm)\n"
        f"- **Déviation de la ligne médiane (MLS)** : {mls:.1f} mm ({mls_dir_txt})\n"
        f"- **Score ICH (Hemphill)** : {ich}/6 "
        f"(GCS={case_info['glasgow_coma_scale']}, âge={case_info.get('patient_age_band', 'Inconnu')}, "
        f"mortalité à 30 j de référence littérature ≈ {mort:.0f}%)"
    )

    severity = "critique" if (mls >= 5.0 or analysis["volume_ml"] >= 30.0 or ich >= 3) else "significative"
    conclusion = (
        f"AVC hémorragique de sévérité {severity} à prédominance **{analysis['primary_subtype']}** "
        f"({analysis['location_region']}), d'un volume mesuré de **{analysis['volume_ml']:.1f} mL** "
        f"{f'avec déviation de la ligne médiane de {mls:.1f} mm' if mls >= 1.5 else 'sans engagement médian majeur'} "
        f"(Score ICH {ich}/6)."
    )

    recs = [
        "- Validation immédiate par un radiologue senior et avis neurovasculaire / neurochirurgical selon le tableau clinique.",
        "- Contrôle strict de la pression artérielle et vérification du bilan d'hémostase / anticoagulants selon les recommandations AVC hémorragique.",
    ]
    if mls >= 5.0 or analysis["volume_ml"] >= 30.0 or analysis["primary_subtype"] in ("SDH", "EDH"):
        recs.append(
            "- **Alerte effet de masse / volume élevé** : discussion neurochirurgicale urgente recommandée "
            "(surveillance d'une hypertension intracrânienne ou d'un engagement)."
        )
    if analysis["ivh_present"]:
        recs.append(
            "- Surveillance rapprochée du risque d'hydrocéphalie aiguë secondaire à l'inondation intraventriculaire."
        )
    if has_cmb_or_css:
        recs.append(
            "- **Marqueurs d'anciens saignements IRM (microbleeds / hémosidérose corticale)** : évoquer une "
            "angiopathie amyloïde cérébrale (critères de Boston) ou une microangiopathie hémorragique ; "
            "réévaluer tout traitement antithrombotique et prévoir une IRM de contrôle (T2*/SWI + FLAIR)."
        )
    recs.append(
        "- Envisager un bilan étiologique vasculaire (angio-TDM / angio-IRM) et une imagerie de contrôle à 24 h pour évaluer une éventuelle expansion de l'hématome."
    )

    return {
        "technique": technique,
        "resultats": resultats,
        "quantification": quantification,
        "conclusion": conclusion,
        "recommandations": "\n".join(recs),
    }


def _build_llm_prompt(case_info: dict, analysis: dict) -> str:
    payload = {
        "anonymous_code": case_info["anonymous_code"],
        "modality": case_info["modality"],
        "mri_sequence": case_info.get("mri_sequence"),
        "patient_age_band": case_info.get("patient_age_band"),
        "patient_sex": case_info.get("patient_sex"),
        "glasgow_coma_scale": case_info.get("glasgow_coma_scale"),
        "num_slices": case_info["num_slices"],
        "slice_thickness_mm": case_info["slice_thickness_mm"],
        "series_description": case_info.get("series_description"),
        "analysis": {
            "hemorrhage_detected": analysis["hemorrhage_detected"],
            "confidence_score": analysis["confidence_score"],
            "primary_subtype": analysis["primary_subtype"],
            "subtypes": analysis["subtypes"],
            "volume_ml": analysis["volume_ml"],
            "volume_abc2_ml": analysis["volume_abc2_ml"],
            "max_diameters_mm": analysis["max_diameters_mm"],
            "midline_shift_mm": analysis["midline_shift_mm"],
            "midline_shift_direction": analysis["midline_shift_direction"],
            "location_region": analysis["location_region"],
            "infratentorial": analysis["infratentorial"],
            "ivh_present": analysis["ivh_present"],
            "mean_hu": analysis.get("mean_hu"),
            "max_hu": analysis.get("max_hu"),
            "signal_ratio": analysis.get("signal_ratio"),
            "ich_score": analysis["ich_score"],
            "estimated_30d_mortality_pct": analysis["estimated_30d_mortality_pct"],
            "key_slice_index": analysis["key_slice_index"],
            "chronic_findings": analysis.get("chronic_findings", []),
            "fazekas_score": analysis.get("fazekas_score"),
        },
    }
    return (
        "Tu es un assistant neuroradiologue expert. À partir EXCLUSIVEMENT des données quantitatives JSON "
        "d'analyse d'imagerie cérébrale ci-dessous (ne jamais inventer de mesures non fournies), rédige une "
        "synthèse clinique structurée en français médical rigoureux et concis.\n"
        "Réponds UNIQUEMENT par un objet JSON valide contenant exactement ces 5 clés textuelles : "
        '"technique", "resultats", "quantification", "conclusion", "recommandations".\n\n'
        f"Données JSON :\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _extract_json_sections(raw_text: str) -> dict[str, str] | None:
    match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    required = ("technique", "resultats", "quantification", "conclusion", "recommandations")
    if not all(k in parsed and isinstance(parsed[k], str) and parsed[k].strip() for k in required):
        return None
    return {k: parsed[k].strip() for k in required}


async def _call_gemini(prompt: str, cfg: Settings) -> tuple[dict[str, str] | None, str]:
    api_key = cfg.gemini_api_key.strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY est vide dans backend/.env")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{cfg.gemini_model}:generateContent"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, headers=headers, json=body)
        if resp.status_code >= 400:
            raise RuntimeError(f"Gemini API HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return _extract_json_sections(text), cfg.gemini_model


async def _call_openai(prompt: str, cfg: Settings) -> tuple[dict[str, str] | None, str]:
    api_key = cfg.openai_api_key.strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY est vide dans backend/.env")
    url = f"{cfg.openai_base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    body = {
        "model": cfg.openai_model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Tu es un assistant neuroradiologue expert. Réponds en JSON strict."},
            {"role": "user", "content": prompt},
        ],
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, headers=headers, json=body)
        if resp.status_code >= 400:
            raise RuntimeError(f"OpenAI API HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
    text = data["choices"][0]["message"]["content"]
    return _extract_json_sections(text), cfg.openai_model


async def _call_ollama(prompt: str, cfg: Settings) -> tuple[dict[str, str] | None, str]:
    url = f"{cfg.ollama_base_url.rstrip('/')}/api/chat"
    body = {
        "model": cfg.ollama_model,
        "stream": False,
        "format": "json",
        "messages": [{"role": "user", "content": prompt}],
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, json=body)
        resp.raise_for_status()
        data = resp.json()
    text = data["message"]["content"]
    return _extract_json_sections(text), cfg.ollama_model


async def generate_clinical_report(
    case_info: dict,
    analysis: dict,
    preferred_provider: str | None = None,
    strict_provider: bool = False,
) -> dict:
    """Generate structured French clinical synthesis using configured LLM or local deterministic fallback."""
    cfg = _fresh_settings()
    provider = (preferred_provider or cfg.llm_provider or "auto").lower().strip()
    prompt = _build_llm_prompt(case_info, analysis)

    providers_to_try: list[str] = []
    if provider == "auto":
        if cfg.gemini_api_key.strip():
            providers_to_try.append("gemini")
        if cfg.openai_api_key.strip():
            providers_to_try.append("openai")
        providers_to_try.append("local_template")
    elif provider in ("gemini", "openai", "ollama"):
        providers_to_try = [provider] if strict_provider else [provider, "local_template"]
    else:
        providers_to_try = ["local_template"]

    sections: dict[str, str] | None = None
    used_provider = "local_template"
    model_name = "NeuroHemo-Clinical-Rules-v1"
    last_error: Exception | None = None

    for cand in providers_to_try:
        if cand == "local_template":
            sections = _build_local_template_sections(case_info, analysis)
            used_provider = "local_template"
            model_name = "NeuroHemo-Clinical-Rules-v1"
            break
        try:
            if cand == "gemini":
                sections, model_name = await _call_gemini(prompt, cfg)
            elif cand == "openai":
                sections, model_name = await _call_openai(prompt, cfg)
            elif cand == "ollama":
                sections, model_name = await _call_ollama(prompt, cfg)
            if sections is not None:
                used_provider = cand
                break
            raise RuntimeError(f"Réponse JSON invalide reçue de {cand}")
        except Exception as exc:
            last_error = exc
            logger.warning("LLM provider '%s' failed: %s", cand, exc)
            if strict_provider:
                raise RuntimeError(f"Échec appel LLM ({cand}) : {exc}") from exc
            continue

    if sections is None:
        if strict_provider and last_error is not None:
            raise RuntimeError(str(last_error)) from last_error
        sections = _build_local_template_sections(case_info, analysis)
        used_provider = "local_template"
        model_name = "NeuroHemo-Clinical-Rules-v1"

    full_markdown = _format_markdown(sections, case_info, analysis)
    return {
        "provider_used": used_provider,
        "model_name": model_name,
        "sections": sections,
        "full_markdown": full_markdown,
    }
