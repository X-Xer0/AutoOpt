import { useParams, Link } from "react-router-dom";
import { useJob, useCancelJob } from "../hooks/useApi";

const STATUS_LABELS: Record<string, string> = {
  CREATED: "Created",
  VALIDATING: "Validating model & dataset",
  DOWNLOADING: "Downloading assets",
  PROFILING: "Profiling system",
  BASELINE_BENCHMARKING: "Running baseline benchmark",
  PLANNING: "Planning optimization candidates",
  QUEUED: "Queued for execution",
  RUNNING: "Running optimization",
  EVALUATING: "Evaluating results",
  EXPORTING: "Exporting artifacts",
  COMPLETED: "Completed",
  PARTIALLY_COMPLETED: "Partially completed",
  CANCELLING: "Cancelling...",
  CANCELLED: "Cancelled",
  FAILED: "Failed",
};

export default function JobDetails() {
  const { id } = useParams<{ id: string }>();
  const job = useJob(id);
  const cancel = useCancelJob();

  const isTerminal = job.data && ["COMPLETED", "PARTIALLY_COMPLETED", "CANCELLED", "FAILED"].includes(job.data.status);

  return (
    <div>
      <div className="flex items-center justify-between mb-4">
        <h1 className="text-2xl font-bold">Job Details</h1>
        <div className="flex gap-2">
          {job.data && ["COMPLETED", "PARTIALLY_COMPLETED"].includes(job.data.status) && (
            <Link
              to={`/jobs/${id}/results`}
              className="px-4 py-2 bg-green-600 text-white rounded text-sm hover:bg-green-700"
            >
              View Results
            </Link>
          )}
          {job.data && !isTerminal && (
            <button
              onClick={() => cancel.mutate(id!)}
              disabled={cancel.isPending}
              className="px-4 py-2 bg-red-600 text-white rounded text-sm hover:bg-red-700 disabled:opacity-50"
            >
              {cancel.isPending ? "Cancelling..." : "Cancel Job"}
            </button>
          )}
        </div>
      </div>

      {job.isLoading && <p className="text-gray-500">Loading job...</p>}
      {job.isError && <p className="text-red-500">Failed to load job.</p>}

      {job.data && (
        <>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-6">
            <InfoBox label="Job ID" value={job.data.id.slice(0, 12) + "..."} />
            <InfoBox label="Objective" value={job.data.objective.replace(/_/g, " ")} />
            <InfoBox label="Search Mode" value={job.data.search_mode || "preset"} />
            <InfoBox
              label="Status"
              value={
                <span className={`inline-block px-2 py-0.5 rounded-full text-xs font-semibold ${
                  job.data.status === "COMPLETED" ? "bg-green-100 text-green-800" :
                  job.data.status === "RUNNING" ? "bg-blue-100 text-blue-800" :
                  job.data.status === "FAILED" ? "bg-red-100 text-red-800" :
                  "bg-yellow-100 text-yellow-800"
                }`}>
                  {STATUS_LABELS[job.data.status] || job.data.status}
                </span>
              }
            />
          </div>

          {job.data && !isTerminal && (
            <div className="bg-blue-50 border border-blue-200 rounded-lg p-4 mb-6">
              <div className="flex items-center gap-2">
                <div className="animate-spin rounded-full h-4 w-4 border-2 border-blue-600 border-t-transparent" />
                <span className="text-sm text-blue-700">
                  Job is running. Progress updates automatically.
                </span>
              </div>
              <div className="mt-2 bg-blue-200 rounded-full h-1.5 w-full">
                <div
                  className="bg-blue-600 rounded-full h-1.5 transition-all duration-500"
                  style={{ width: `${(() => {
                    const cands = job.data.candidates ?? [];
                    if (!cands.length) return 0;
                    const done = cands.filter((c: { status: string }) =>
                      ["COMPLETED", "FAILED", "CANCELLED", "FAILED_CONSTRAINT"].includes(c.status)
                    ).length;
                    return Math.round((done / cands.length) * 100);
                  })()}%` }}
                />
              </div>
              <p className="text-xs text-blue-700 mt-1">
                {(job.data.candidates ?? []).filter((c: { status: string }) =>
                  ["COMPLETED", "FAILED", "CANCELLED", "FAILED_CONSTRAINT"].includes(c.status)
                ).length}
                {" / "}
                {(job.data.candidates ?? []).length} candidates finished
              </p>
            </div>
          )}

          {job.data.constraints && Object.keys(job.data.constraints).length > 0 && (
            <div className="bg-gray-50 rounded-lg p-4 mb-6 text-sm">
              <h3 className="font-semibold mb-2">Constraints</h3>
              <div className="grid grid-cols-2 gap-2">
                {Object.entries(job.data.constraints).map(([key, val]) => (
                  <div key={key} className="flex justify-between">
                    <span className="text-gray-500">{key.replace(/_/g, " ")}</span>
                    <span className="font-medium">{val}</span>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="bg-white rounded-lg shadow p-4">
            <h3 className="font-semibold mb-3">Candidates ({job.data.candidates?.length || 0})</h3>
            {job.data.candidates && job.data.candidates.length > 0 ? (
              <div className="space-y-2">
                {job.data.candidates.map((c) => (
                  <div
                    key={c.id}
                    className={`border rounded-lg p-3 flex items-center justify-between text-sm ${
                      c.status === "COMPLETED" ? "border-green-200 bg-green-50" :
                      c.status === "RUNNING" ? "border-blue-200 bg-blue-50" :
                      c.status === "FAILED" ? "border-red-200 bg-red-50" :
                      c.status === "CANCELLED" ? "border-gray-200 bg-gray-50" :
                      "border-gray-200"
                    }`}
                  >
                    <div>
                      <span className="font-medium">
                        {c.is_baseline ? "Baseline" : c.plugin_ids.join(" → ")}
                      </span>
                      {c.failure_reason && (
                        <span className="text-red-600 text-xs ml-2">{c.failure_reason}</span>
                      )}
                    </div>
                    <span className={`px-2 py-0.5 rounded text-xs font-medium ${
                      c.status === "COMPLETED" ? "bg-green-200 text-green-800" :
                      c.status === "RUNNING" ? "bg-blue-200 text-blue-800" :
                      c.status === "FAILED" ? "bg-red-200 text-red-800" :
                      "bg-gray-200 text-gray-700"
                    }`}>
                      {c.status}
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-gray-500 text-sm">No candidates created yet.</p>
            )}
          </div>
        </>
      )}
    </div>
  );
}

function InfoBox({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="bg-white rounded-lg shadow p-3">
      <p className="text-xs text-gray-500">{label}</p>
      <div className="font-medium text-sm mt-1">{value}</div>
    </div>
  );
}
