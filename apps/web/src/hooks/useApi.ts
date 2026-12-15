import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import {
  fetchSystemCapabilities,
  fetchModels,
  registerModel,
  uploadModel,
  downloadArtifactUrl,
  fetchDatasets,
  registerDataset,
  fetchHardwareProfiles,
  createJob,
  previewJob,
  fetchJobs,
  fetchJob,
  cancelJob,
  deleteJob,
  fetchJobMetrics,
  fetchJobRecommendation,
  fetchPareto,
} from "../api/client";

export function useSystemCapabilities() {
  return useQuery({ queryKey: ["system-capabilities"], queryFn: fetchSystemCapabilities });
}

export function useModels() {
  return useQuery({ queryKey: ["models"], queryFn: fetchModels, staleTime: 60_000 });
}

export function useRegisterModel() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (hf_model_id: string) => registerModel(hf_model_id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["models"] }),
  });
}

export function useDatasets() {
  return useQuery({ queryKey: ["datasets"], queryFn: fetchDatasets, staleTime: 60_000 });
}

export function useRegisterDataset() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: Record<string, unknown>) => registerDataset(body),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["datasets"] }),
  });
}

export function useHardwareProfiles() {
  return useQuery({ queryKey: ["hardware-profiles"], queryFn: fetchHardwareProfiles, staleTime: 60_000 });
}

export function useJobs() {
  return useQuery({
    queryKey: ["jobs"],
    queryFn: fetchJobs,
    refetchInterval: 10_000,
    staleTime: 5_000,
  });
}

export function useJob(jobId: string | undefined) {
  return useQuery({
    queryKey: ["job", jobId],
    queryFn: () => fetchJob(jobId!),
    enabled: !!jobId,
    staleTime: 5_000,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (!status || ["COMPLETED", "CANCELLED", "FAILED", "PARTIALLY_COMPLETED"].includes(status)) {
        return false;
      }
      return 3_000;
    },
  });
}

export function useCreateJob() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: Record<string, unknown>) => createJob(body),
    onSuccess: (job) => {
      qc.invalidateQueries({ queryKey: ["jobs"] });
      qc.invalidateQueries({ queryKey: ["system-capabilities"] });
      qc.invalidateQueries({ queryKey: ["job", job.id] });
    },
  });
}

export function usePreviewJob() {
  return useMutation({
    mutationFn: (body: Record<string, unknown>) => previewJob(body),
  });
}

export function useCancelJob() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (jobId: string) => cancelJob(jobId),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["jobs"] });
      qc.invalidateQueries({ queryKey: ["job"] });
    },
  });
}

export function useDeleteJob() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (jobId: string) => deleteJob(jobId),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["jobs"] }),
  });
}

export function useJobMetrics(jobId: string | undefined) {
  return useQuery({
    queryKey: ["job-metrics", jobId],
    queryFn: () => fetchJobMetrics(jobId!),
    enabled: !!jobId,
    staleTime: 5_000,
    refetchInterval: (query) => {
      const data = query.state.data;
      if (!data || data.length === 0) return 3_000;
      const allDone = data.every(
        (m) => !["QUEUED", "RUNNING", "EVALUATING", "EXPORTING"].includes(m.status)
      );
      return allDone ? false : 3_000;
    },
  });
}

export function useJobRecommendation(jobId: string | undefined, enabled: boolean = false) {
  return useQuery({
    queryKey: ["job-recommendation", jobId],
    queryFn: () => fetchJobRecommendation(jobId!),
    enabled: !!jobId && enabled,
    staleTime: 10_000,
  });
}

export function usePareto(jobId: string | undefined, enabled: boolean = false) {
  return useQuery({
    queryKey: ["pareto", jobId],
    queryFn: () => fetchPareto(jobId!),
    enabled: !!jobId && enabled,
    staleTime: 10_000,
  });
}

export function useUploadModel() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({
      name,
      modelFile,
      configFile,
      tokenizerFile,
    }: {
      name: string;
      modelFile: File;
      configFile?: File;
      tokenizerFile?: File;
    }) => uploadModel(name, modelFile, configFile, tokenizerFile),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["models"] }),
  });
}

export { downloadArtifactUrl };
