# NeuroHemo AI — Plateforme d'Analyse des AVC Hémorragiques (Scanner CT & IRM)

Application web complète (Next.js + FastAPI) dédiée à l'analyse d'examens **DICOM (`.dcm` / `.zip`)** de **Scanner cérébral (CT)** et d'**IRM cérébrale (SWI, T2*, FLAIR, T1, DWI)** pour la détection, la segmentation, la quantification et la synthèse clinique des accidents vasculaires cérébraux hémorragiques.

> **Avertissement médical** : NeuroHemo AI est un outil logiciel d'aide à l'analyse et à la recherche **non certifié dispositif médical (CE/FDA)**. Toute interprétation clinique et décision thérapeutique relève exclusivement du médecin radiologue / clinicien qualifié.

## Fonctionnalités principales

- **Ingestion & Anonymisation DICOM stricte (HIPAA / RGPD)** :
  - Import de séries multi-coupes `.dcm` ou d'archives `.zip` (CT et IRM uniquement).
  - Purge automatique des balises identifiantes (`PatientName`, `PatientID`, `PatientBirthDate`, `InstitutionName`, `ReferringPhysicianName`, balises privées) et régénération des UIDs DICOM (`StudyInstanceUID`, `SeriesInstanceUID`, `SOPInstanceUID`).
  - Tri géométrique par `ImagePositionPatient`, calibration en **Unités Hounsfield (HU)** sur CT et détection automatique de la séquence IRM (`SWI`, `T2*`, `FLAIR`, `T1`, `DWI`).
- **Visualiseur DICOM médical 16-bit temps réel** :
  - Fenêtrage HU temps réel côté client (préréglages *Cerveau 80/40*, *Sang/AVC 150/50*, *Sous-dural 200/80*, *Os 2500/500*, plus préréglages IRM et réglages manuels WW/WL).
  - Sonde curseur affichant en direct les coordonnées `(X, Y)`, la densité en **HU** (ou intensité IRM) et le sous-type segmenté.
  - Outil **Règle physique (mm)** calibré sur `PixelSpacing`, zoom/pan, lecture ciné, navigation clavier/molette et graphique interactif du profil hémorragique par coupe.
  - Superposition du **masque de segmentation 3D coloré** et de la **déviation de la ligne médiane (MLS)**.
- **Pipeline IA hybride (Local + Deep Learning extensible)** :
  - Architecture PyTorch 2.5D multi-tâche prête à charger des poids entraînés (`backend/ai_models/hemorrhage_net.py`, support GPU CUDA).
  - Moteur radiologique quantitatif intégré actif par défaut : extraction intracrânienne CT/IRM, segmentation 3D, classification des 5 sous-types (**IPH**, **IVH**, **SAH**, **SDH**, **EDH**), volumétrie exacte voxel-par-voxel et méthode **ABC/2 (Kothari)**, estimation de la **déviation de la ligne médiane (mm)** et calcul temps réel du **Score ICH (Hemphill 0–6)**.
- **Synthèse clinique LLM & Export PDF / JSON** :
  - Génération structurée (Technique, Résultats, Quantification, Conclusion, Recommandations) via **Gemini API**, **OpenAI API**, **Ollama local** (100% hors-ligne) ou **moteur clinique déterministe local** sans clé API.
  - Annotations médecin éditables et export **PDF clinique** (incluant la coupe clé annotée) et **JSON structuré**.
- **3 cas DICOM de démonstration intégrés** : génération à la volée de véritables séries `.dcm` (CT IPH+IVH avec MLS, CT SDH aigu en croissant, IRM SWI/T2* lobaire).

## Démarrage rapide (Windows)

### 1. Backend FastAPI
```powershell
cd backend
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```
API interactive Swagger : `http://127.0.0.1:8000/docs`

### 2. Frontend Next.js
```powershell
npm.cmd --prefix frontend run dev
```
Interface Web : `http://localhost:3000`

Ou lancez les deux en une commande :
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start-dev.ps1
```

## Configuration optionnelle (LLM & poids PyTorch)

Copiez `backend/.env.example` vers `backend/.env` pour activer :
- `GEMINI_API_KEY`, `OPENAI_API_KEY` ou `OLLAMA_BASE_URL` pour la rédaction LLM ;
- `AI_MODEL_WEIGHTS` pour brancher un checkpoint PyTorch/MONAI (`NeuroHemoMultiTaskNet`).

## Tests automatisés

```powershell
backend\.venv\Scripts\pytest.exe backend\tests\test_pipeline.py -v
npm.cmd --prefix frontend run typecheck
npm.cmd --prefix frontend run build
```
