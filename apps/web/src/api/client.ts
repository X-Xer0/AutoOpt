const API_BASE = (import.meta.env.VITE_API_URL || "/api/v1").replace(/\/$/, "");
const API_KEY = import.meta.env.VITE_API_KEY as string | undefined;

function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
  return API_KEY ? { ...extra, "X-API-Key": API_KEY } : extra;
}

export async function apiGet<T = unknown>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, { headers: authHeaders() });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  if (res.status === 204) return undefined as T;
  return res.json();
}

export async function apiPost<T = unknown>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  if (res.status === 204) return undefined as T;
  return res.json();
}

export async function apiDelete(path: string): Promise<void> {
  const res = await fetch(`${API_BASE}${path}`, { method: "DELETE", headers: authHeaders() });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
}

export interface SystemCapabilities {
  os: string;
  cpu_model: string;
  cpu_cores: number;
  ram_mb: number;
  has_avx2: boolean;
  has_avx512: boolean;
  models_registered: number;
  datasets_registered: number;
  jobs_total: number;
  jobs_running: number;
  gpu_model: string | null;
  python_version: string;
  pytorch_version: string;
  transformers_version: string;
  onnxruntime_version: string;
  optuna_version: string;
  plugins_available: { id: string; name: string; available: boolean }[];
}

export interface ModelInfo {
  id: string;
  hf_model_id: string;
  revision: string;
  architecture: string;
  num_parameters: number;
  status: string;
}

export interface DatasetInfo {
  id: string;
  name: string;
  hf_dataset_id: string;
  status: string;
}

export interface HardwareProfile {
  id: string;
  name: string;
  cpu_cores: number;
  ram_mb: number;
  has_gpu: boolean;
  is_auto_detected: boolean;
}

export interface JobInfo {
  id: string;
  model_id: string;
  dataset_id: string;
  hardware_profile_id: string;
  objective: string;
  constraints: Record<string, number>;
  status: string;
  cancel_requested: boolean;
  candidate_count: number;
  candidates?: CandidateRun[];
  created_at: string;
  recommendation_explanation?: string;
  recommended_candidate_id?: string;
  search_mode?: string;
}

export interface CandidateRun {
  id: string;
  job_id: string;
  pipeline_spec: { steps: { plugin_id: string; params: Record<string, unknown> }[] };
  plugin_ids: string[];
  status: string;
  is_baseline: boolean;
  failure_reason?: string;
}

export interface CandidateMetric {
  candidate_id: string;
  plugin_ids: string[];
  status: string;
  is_baseline: boolean;
  failure_reason?: string;
  metric: MetricData | null;
}

export interface MetricData {
  task_metric_name?: string;
  task_metric_value: number;
  model_size_bytes: number;
  total_params: number;
  sparsity_pct: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  throughput_samples_per_sec: number;
  peak_ram_mb: number;
}

export async function fetchSystemCapabilities() {
  return apiGet<SystemCapabilities>("/system/capabilities");
}

export async function fetchModels() {
  return apiGet<ModelInfo[]>("/models");
}

export async function registerModel(hf_model_id: string) {
  return apiPost<ModelInfo>("/models", { hf_model_id });
}

export async function fetchDatasets() {
  return apiGet<DatasetInfo[]>("/datasets");
}

export async function registerDataset(body: Record<string, unknown>) {
  return apiPost<DatasetInfo>("/datasets", body);
}

export async function fetchHardwareProfiles() {
  return apiGet<HardwareProfile[]>("/hardware-profiles");
}

export async function createJob(body: Record<string, unknown>) {
  return apiPost<JobInfo>("/jobs", body);
}

export async function previewJob(body: Record<string, unknown>) {
  return apiPost<{ candidates: { name: string; steps: string[]; description: string }[]; total: number }>(
    "/jobs/preview",
    body
  );
}

export async function fetchJobs() {
  return apiGet<JobInfo[]>("/jobs");
}

export async function fetchJob(jobId: string) {
  return apiGet<JobInfo>(`/jobs/${encodeURIComponent(jobId)}`);
}

export async function cancelJob(jobId: string) {
  return apiPost(`/jobs/${encodeURIComponent(jobId)}/cancel`);
}

export async function deleteJob(jobId: string) {
  return apiDelete(`/jobs/${encodeURIComponent(jobId)}`);
}

export async function fetchJobMetrics(jobId: string) {
  return apiGet<CandidateMetric[]>(`/jobs/${encodeURIComponent(jobId)}/metrics`);
}

export async function fetchJobRecommendation(jobId: string) {
  return apiGet<{ recommended_candidate_id: string; explanation: string }>(
    `/jobs/${encodeURIComponent(jobId)}/recommendation`
  );
}

export async function fetchPareto(jobId: string) {
  return apiGet<{ pareto_candidate_ids: string[] }>(`/jobs/${encodeURIComponent(jobId)}/pareto`);
}

export async function fetchCandidateManifest(candidateId: string) {
  return apiGet(`/candidates/${encodeURIComponent(candidateId)}/manifest`);
}

export async function retryCandidate(candidateId: string) {
  return apiPost(`/candidates/${encodeURIComponent(candidateId)}/retry`);
}

export async function uploadModel(
  name: string,
  modelFile: File,
  configFile?: File,
  tokenizerFile?: File,
) {
  const formData = new FormData();
  formData.append("name", name);
  formData.append("file", modelFile);
  if (configFile) formData.append("config_file", configFile);
  if (tokenizerFile) formData.append("tokenizer_file", tokenizerFile);

  const res = await fetch(`${API_BASE}/models/upload`, {
    method: "POST",
    body: formData,
    headers: authHeaders(),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Upload failed: ${res.status}`);
  }
  return res.json();
}

export function downloadArtifactUrl(candidateId: string): string {
  return `${API_BASE}/artifacts/download/${encodeURIComponent(candidateId)}`;
}
