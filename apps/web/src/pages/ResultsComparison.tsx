import { useParams, Link } from "react-router-dom";
import { useJob, useJobMetrics, usePareto, useJobRecommendation, downloadArtifactUrl } from "../hooks/useApi";
import {
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  ZAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";

export default function ResultsComparison() {
  const { id } = useParams<{ id: string }>();
  const job = useJob(id);
  const metrics = useJobMetrics(id);
  const isTerminal = job.data && ["COMPLETED", "PARTIALLY_COMPLETED"].includes(job.data.status);
  const pareto = usePareto(id, !!isTerminal);
  const recommendation = useJobRecommendation(id, !!isTerminal);

  if (metrics.isLoading) {
    return <div className="text-gray-500">Loading results...</div>;
  }
  if (metrics.isError || !metrics.data) {
    return <div className="text-red-500">Failed to load results.</div>;
  }

  const data = metrics.data;
  const paretoIds = new Set(pareto.data?.pareto_candidate_ids || []);

  const completed = data.filter((d) => d.metric && d.status === "COMPLETED");
  const failed = data.filter((d) => d.status === "FAILED" || d.status === "FAILED_CONSTRAINT");

  const scatterData = completed.map((d) => ({
    name: d.is_baseline ? "Baseline" : d.plugin_ids.join("+"),
    sizeMB: d.metric!.model_size_bytes / (1024 * 1024),
    latencyMs: d.metric!.p95_latency_ms,
    quality: d.metric!.task_metric_value ?? null,
    throughput: d.metric!.throughput_samples_per_sec,
    isPareto: !pareto.isSuccess ? "Unknown" : paretoIds.has(d.candidate_id) ? "Pareto Optimal" : "Dominated",
    id: d.candidate_id,
  }));

  const formatPlugin = (plugins: string[]) => {
    if (plugins.length === 0) return "Baseline";
    return plugins.map((p) => p.replace(/_/g, " ")).join(" → ");
  };

  return (
    <div>
      <div className="flex items-center justify-between mb-4">
        <h1 className="text-2xl font-bold">Results Comparison</h1>
        <Link to={`/jobs/${id}`} className="text-sm text-indigo-600 hover:underline">
          Back to Job
        </Link>
      </div>

      {recommendation.data && (
        <div className="bg-green-50 border border-green-300 rounded-lg p-4 mb-6">
          <h2 className="text-lg font-semibold text-green-900 mb-1">Recommendation</h2>
          <p className="text-sm text-green-800">{recommendation.data.explanation}</p>
        </div>
      )}

      {scatterData.length > 0 && (
        <div className="bg-white rounded-lg shadow p-4 mb-6">
          <h2 className="font-semibold mb-3">Pareto Frontier: Size vs Latency</h2>
          <p className="text-xs text-gray-400 mb-2">
            Results are specific to this hardware profile. Blue = Pareto optimal (best trade-offs).
          </p>
          <ResponsiveContainer width="100%" height={350}>
            <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis
                dataKey="sizeMB"
                name="Size"
                unit=" MB"
                type="number"
                label={{ value: "Model Size (MB)", position: "bottom", offset: -5 }}
              />
              <YAxis
                dataKey="latencyMs"
                name="P95 Latency"
                unit=" ms"
                type="number"
                label={{ value: "P95 Latency (ms)", angle: -90, position: "left" }}
              />
              <ZAxis dataKey="throughput" range={[60, 300]} name="Throughput" />
              <Tooltip
                cursor={{ strokeDasharray: "3 3" }}
                content={({ payload }) => {
                  if (!payload || payload.length === 0) return null;
                  const d = payload[0]?.payload;
                  if (!d) return null;
                  return (
                    <div className="bg-white border rounded-lg shadow-lg p-3 text-xs">
                      <p className="font-semibold">{d.name}</p>
                      <p>Size: {d.sizeMB.toFixed(1)} MB</p>
                      <p>P95 Latency: {d.latencyMs.toFixed(2)} ms</p>
                      <p>Thru: {d.throughput.toFixed(1)} samples/s</p>
                      <p className={d.isPareto === "Pareto Optimal" ? "text-green-600 font-semibold" : "text-gray-500"}>
                        {d.isPareto}
                      </p>
                    </div>
                  );
                }}
              />
              <Legend />
              <Scatter name="Pareto Optimal" data={scatterData.filter((d) => d.isPareto === "Pareto Optimal")} fill="#3B82F6" />
              <Scatter name="Dominated" data={scatterData.filter((d) => d.isPareto === "Dominated")} fill="#9CA3AF" />
              <Scatter name="Candidates (Pareto pending)" data={scatterData.filter((d) => d.isPareto === "Unknown")} fill="#9CA3AF" />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      )}

      <div className="bg-white rounded-lg shadow p-4 mb-6">
        <h2 className="font-semibold mb-3">All Candidates</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b text-left text-gray-500">
                <th className="py-2 pr-3">Technique</th>
                <th className="py-2 pr-3">Status</th>
                <th className="py-2 pr-3">Size</th>
                <th className="py-2 pr-3">P95 Latency</th>
                <th className="py-2 pr-3">Accuracy</th>
                <th className="py-2 pr-3">Throughput</th>
                <th className="py-2 pr-3">Peak RAM</th>
                <th className="py-2 pr-3">Pareto</th>
                <th className="py-2">Download</th>
              </tr>
            </thead>
            <tbody>
              {data.map((d) => (
                <tr key={d.candidate_id} className="border-b hover:bg-gray-50">
                  <td className="py-2 pr-3 font-medium">
                    {formatPlugin(d.plugin_ids)}
                  </td>
                  <td className="py-2 pr-3">
                    <span className={`inline-block px-2 py-0.5 rounded text-xs font-medium ${
                      d.status === "COMPLETED" ? "bg-green-100 text-green-800" :
                      d.status === "FAILED_CONSTRAINT" ? "bg-orange-100 text-orange-800" :
                      d.status === "FAILED" ? "bg-red-100 text-red-800" :
                      "bg-gray-100 text-gray-700"
                    }`}>
                      {d.status}
                    </span>
                    {d.failure_reason && (
                      <div className="text-xs text-red-500 mt-1">{d.failure_reason}</div>
                    )}
                  </td>
                  <td className="py-2 pr-3">
                    {d.metric ? `${(d.metric.model_size_bytes / (1024 * 1024)).toFixed(1)} MB` : "--"}
                  </td>
                  <td className="py-2 pr-3">
                    {d.metric ? `${d.metric.p95_latency_ms.toFixed(2)} ms` : "--"}
                  </td>
                  <td className="py-2 pr-3">
                    {d.metric && d.metric.task_metric_name === "accuracy" ? `${(d.metric.task_metric_value * 100).toFixed(1)}%` : "--"}
                  </td>
                  <td className="py-2 pr-3">
                    {d.metric ? `${d.metric.throughput_samples_per_sec.toFixed(1)}/s` : "--"}
                  </td>
                  <td className="py-2 pr-3">
                    {d.metric ? `${d.metric.peak_ram_mb.toFixed(0)} MB` : "--"}
                  </td>
                  <td className="py-2">
                    {paretoIds.has(d.candidate_id) && (
                      <span className="text-blue-600 font-semibold">Pareto</span>
                    )}
                  </td>
                  <td className="py-2">
                    {d.status === "COMPLETED" && (
                      <a
                        href={downloadArtifactUrl(d.candidate_id)}
                        className="text-indigo-600 hover:underline text-xs font-medium"
                      >
                        Download
                      </a>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {failed.length > 0 && (
          <p className="text-xs text-gray-400 mt-2">
            {failed.length} candidate(s) failed or violated constraints.
          </p>
        )}
      </div>
    </div>
  );
}
