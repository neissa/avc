# Modèles locaux Deep Learning — NeuroHemo AI

Le fichier `hemorrhage_net.py` fournit l'architecture PyTorch 2.5D multi-tâche (`NeuroHemoMultiTaskNet`) qui prédit conjointement :
1. **Un masque de segmentation 6 classes** (`0=Fond`, `1=IPH`, `2=IVH`, `3=SAH`, `4=SDH`, `5=EDH`) à partir des 3 fenêtres CT standard (Cerveau `80/40`, Sous-dural `200/80`, Os/Tissus `2800/600`) ou des coupes IRM normalisées.
2. **Les probabilités multi-labels** des 5 sous-types d'hémorragie intracrânienne.

## Activer un modèle PyTorch / MONAI entraîné

1. Installez PyTorch avec support CUDA (recommandé sur GPU NVIDIA) :
   ```bash
   pip install torch torchvision monai
   ```
2. Entraînez ou placez un checkpoint compatible `NeuroHemoMultiTaskNet` (ex. entraîné sur RSNA Intracranial Hemorrhage / CQ500 / INSTANCE 2022) dans `backend/ai_models/weights/neurohemo_unet.pt`.
3. Configurez dans `backend/.env` :
   ```env
   AI_ENGINE_MODE="auto"
   AI_MODEL_WEIGHTS="./ai_models/weights/neurohemo_unet.pt"
   ```

Sans fichier de poids externe, NeuroHemo AI utilise automatiquement son **moteur radiologique quantitatif hybride** (extraction de la boîte crânienne, seuillage Hounsfield 50–95 HU pour le Scanner CT, détection de susceptibilité T2*/SWI & hyperintensité FLAIR/T1/DWI pour l'IRM, morphométrie 3D, classification anatomique des 5 sous-types, volumétrie exacte + ABC/2 et calcul de la déviation de la ligne médiane).
