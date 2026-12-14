import type {
  AnalysisOut,
  ClinicalReportOut,
  PatientCaseDetail,
  PatientCaseSummary,
  SliceDataResponse,
  SystemCapabilities,
} from "@/types/medical";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://127.0.0.1:8000";

async function handleResponse<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let msg = `Erreur HTTP ${resp.status}`;
    try {
      const data = await resp.json();
      if (data?.detail) msg = String(data.detail);
    } catch {
      // ignore json parse error
    }
    throw new Error(msg);
  }
  return (await resp.json()) as T;
}

export async function fetchCapabilities(): Promise<SystemCapabilities> {
  const resp = await fetch(`${API_BASE}/api/capabilities`, { cache: "no-store" });
  return handleResponse<SystemCapabilities>(resp);
}

export async function fetchCases(): Promise<PatientCaseSummary[]> {
  const resp = await fetch(`${API_BASE}/api/cases`, { cache: "no-store" });
  return handleResponse<PatientCaseSummary[]>(resp);
}

export async function fetchCaseDetail(caseId: string): Promise<PatientCaseDetail> {
  const resp = await fetch(`${API_BASE}/api/cases/${caseId}`, { cache: "no-store" });
  return handleResponse<PatientCaseDetail>(resp);
}

export async function seedDemoCases(): Promise<{ created_cases: PatientCaseSummary[]; message: string }> {
  const resp = await fetch(`${API_BASE}/api/cases/seed-demo`, { method: "POST" });
  return handleResponse(resp);
}

export async function uploadDicomSeries(params: {
  files: File[];
  clinicalLabel: string;
  patientAgeYears?: number | null;
  patientSex?: string;
  glasgowComaScale: number;
  onProgress?: (info: { loaded: number; total: number; percent: number; phase: "uploading" | "processing" }) => void;
}): Promise<PatientCaseDetail> {
  const fd = new FormData();
  for (const file of params.files) {
    fd.append("files", file);
  }
  fd.append("clinical_label", params.clinicalLabel || "Série DICOM importée");
  if (params.patientAgeYears != null && !Number.isNaN(params.patientAgeYears)) {
    fd.append("patient_age_years", String(params.patientAgeYears));
  }
  if (params.patientSex) {
    fd.append("patient_sex", params.patientSex);
  }
  fd.append("glasgow_coma_scale", String(params.glasgowComaScale));
  fd.append("auto_analyze", "true");

  return new Promise<PatientCaseDetail>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}/api/cases/upload`);

    xhr.upload.onprogress = (ev) => {
      if (!params.onProgress) return;
      const total = ev.lengthComputable && ev.total > 0 ? ev.total : 1;
      const percent = Math.min(100, Math.round((ev.loaded / total) * 100));
      params.onProgress({
        loaded: ev.loaded,
        total: ev.total,
        percent,
        phase: percent >= 100 ? "processing" : "uploading",
      });
    };

    xhr.upload.onload = () => {
      if (params.onProgress) {
        params.onProgress({ loaded: 1, total: 1, percent: 100, phase: "processing" });
      }
    };

    xhr.onload = () => {
      try {
        const parsed = JSON.parse(xhr.responseText || "{}");
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(parsed as PatientCaseDetail);
        } else {
          reject(new Error(parsed?.detail ? String(parsed.detail) : `Erreur HTTP ${xhr.status}`));
        }
      } catch {
        reject(new Error(`Erreur HTTP ${xhr.status}`));
      }
    };

    xhr.onerror = () => {
      reject(new Error("Impossible de joindre le serveur backend (vérifiez le port 8000)."));
    };

    xhr.send(fd);
  });
}

export async function deleteCase(caseId: string): Promise<void> {
  const resp = await fetch(`${API_BASE}/api/cases/${caseId}`, { method: "DELETE" });
  await handleResponse(resp);
}

export async function updateClinicalParams(
  caseId: string,
  payload: {
    clinical_label?: string;
    patient_age_years?: number;
    patient_sex?: string;
    glasgow_coma_scale?: number;
  }
): Promise<PatientCaseDetail> {
  const resp = await fetch(`${API_BASE}/api/cases/${caseId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleResponse<PatientCaseDetail>(resp);
}

export async function fetchSliceData(caseId: string, sliceIndex: number): Promise<SliceDataResponse> {
  const resp = await fetch(`${API_BASE}/api/cases/${caseId}/slices/${sliceIndex}`, {
    cache: "no-store",
  });
  return handleResponse<SliceDataResponse>(resp);
}

export async function runCaseAnalysis(caseId: string): Promise<AnalysisOut> {
  const resp = await fetch(`${API_BASE}/api/cases/${caseId}/analyze`, { method: "POST" });
  return handleResponse<AnalysisOut>(resp);
}

export async function regenerateClinicalReport(
  caseId: string,
  provider: string
): Promise<ClinicalReportOut> {
  const resp = await fetch(`${API_BASE}/api/cases/${caseId}/report`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ provider }),
  });
  return handleResponse<ClinicalReportOut>(resp);
}

export async function saveClinicianNotes(
  caseId: string,
  notes: string
): Promise<ClinicalReportOut> {
  const resp = await fetch(`${API_BASE}/api/cases/${caseId}/report/notes`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ clinician_notes: notes }),
  });
  return handleResponse<ClinicalReportOut>(resp);
}

export function getPdfExportUrl(caseId: string): string {
  return `${API_BASE}/api/cases/${caseId}/export/pdf`;
}

export function getJsonExportUrl(caseId: string): string {
  return `${API_BASE}/api/cases/${caseId}/export/json`;
}
