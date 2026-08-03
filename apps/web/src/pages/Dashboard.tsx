import { Link } from "react-router-dom";
import { useSystemCapabilities, useJobs } from "../hooks/useApi";

export default function Dashboard() {
  const caps = useSystemCapabilities();
  const jobs = useJobs();

  const statusColors: Record<string, string> = {
    COMPLETED: "bg-green-100 text-green-800",
    RUNNING: "bg-blue-100 text-blue-800",
    QUEUED: "bg-yellow-100 text-yellow-800",
    CANCELLED: "bg-gray-100 text-gray-800",
    CANCELLING: "bg-orange-100 text-orange-800",
    FAILED: "bg-red-100 text-red-800",
    PARTIALLY_COMPLETED: "bg-teal-100 text-teal-800",
    EVALUATING: "bg-purple-100 text-purple-800",
    PLANNING: "bg-indigo-100 text-indigo-800",
    BASELINE_BENCHMARKING: "bg-cyan-100 text-cyan-800",
  };

  return (
    <div>
      <h1 className="text-2xl font-bold mb-4">Dashboard</h1>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 mb-8">
        <StatCard
          label="CPU Cores"
          value={caps.data?.cpu_cores ?? "--"}
          detail={caps.data?.cpu_model}
        />
        <StatCard
          label="RAM"
          value={caps.data ? `${(caps.data.ram_mb / 1024).toFixed(1)} GB` : "--"}
          detail={caps.data?.has_avx512 ? "AVX-512" : caps.data?.has_avx2 ? "AVX2" : ""}
        />
        <StatCard
          label="Models"
          value={caps.data?.models_registered ?? "--"}
          detail="registered"
        />
        <StatCard
          label="Jobs Running"
          value={caps.data?.jobs_running ?? "--"}
          detail={`${caps.data?.jobs_total ?? 0} total`}
        />
      </div>

      <div className="bg-white rounded-lg shadow p-4 mb-6">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-lg font-semibold">Quick Actions</h2>
        </div>
        <div className="flex flex-wrap gap-3">
          <Link
            to="/jobs/new"
            className="px-4 py-2 bg-indigo-600 text-white rounded-lg hover:bg-indigo-700 text-sm font-medium"
          >
            New Optimization Job
          </Link>
          <Link
            to="/registry"
            className="px-4 py-2 border border-gray-300 text-gray-700 rounded-lg hover:bg-gray-50 text-sm font-medium"
          >
            Registry
          </Link>
          <Link
            to="/system"
            className="px-4 py-2 border border-gray-300 text-gray-700 rounded-lg hover:bg-gray-50 text-sm font-medium"
          >
            System Info
          </Link>
        </div>
      </div>

      <div className="bg-white rounded-lg shadow p-4">
        <h2 className="text-lg font-semibold mb-3">Recent Jobs</h2>
        {jobs.isLoading && <p className="text-gray-500">Loading jobs...</p>}
        {jobs.isError && <p className="text-red-500">Failed to load jobs.</p>}
        {jobs.data && jobs.data.length === 0 && (
          <p className="text-gray-500">
            No jobs yet.{" "}
            <Link to="/jobs/new" className="text-indigo-600 underline">
              Create your first job
            </Link>
            .
          </p>
        )}
        {jobs.data && jobs.data.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b text-left text-gray-500">
                  <th className="py-2 pr-4">Job ID</th>
                  <th className="py-2 pr-4">Objective</th>
                  <th className="py-2 pr-4">Candidates</th>
                  <th className="py-2 pr-4">Status</th>
                  <th className="py-2">Actions</th>
                </tr>
              </thead>
              <tbody>
                {jobs.data.map((j) => (
                  <tr key={j.id} className="border-b hover:bg-gray-50">
                    <td className="py-2 pr-4 font-mono text-xs">{j.id.slice(0, 8)}...</td>
                    <td className="py-2 pr-4 capitalize">{j.objective.replace(/_/g, " ")}</td>
                    <td className="py-2 pr-4">{j.candidate_count}</td>
                    <td className="py-2 pr-4">
                      <span
                        className={`inline-block px-2 py-0.5 rounded-full text-xs font-medium ${statusColors[j.status] || "bg-gray-100"}`}
                      >
                        {j.status}
                      </span>
                    </td>
                    <td className="py-2">
                      <Link
                        to={
                          ["COMPLETED", "PARTIALLY_COMPLETED"].includes(j.status)
                            ? `/jobs/${j.id}/results`
                            : `/jobs/${j.id}`
                        }
                        className="text-indigo-600 hover:underline text-sm"
                      >
                        {["COMPLETED", "PARTIALLY_COMPLETED"].includes(j.status) ? "Results" : "View"}
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

function StatCard({
  label,
  value,
  detail,
}: {
  label: string;
  value: string | number;
  detail?: string;
}) {
  return (
    <div className="bg-white rounded-lg shadow p-4">
      <p className="text-sm text-gray-500">{label}</p>
      <p className="text-2xl font-semibold">{value}</p>
      {detail && <p className="text-xs text-gray-400 mt-1">{detail}</p>}
    </div>
  );
}
