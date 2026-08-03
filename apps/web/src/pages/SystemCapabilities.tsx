import { useSystemCapabilities } from "../hooks/useApi";

export default function SystemCapabilities() {
  const caps = useSystemCapabilities();

  if (caps.isLoading) return <p className="text-gray-500">Loading system info...</p>;
  if (caps.isError || !caps.data) return <p className="text-red-500">Failed to load system info.</p>;

  const d = caps.data;

  return (
    <div>
      <h1 className="text-2xl font-bold mb-4">System Capabilities</h1>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="bg-white rounded-lg shadow p-4">
          <h2 className="font-semibold mb-3">Hardware</h2>
          <div className="space-y-2 text-sm">
            <Row label="CPU Model" value={d.cpu_model} />
            <Row label="Cores" value={`${d.cpu_cores} logical`} />
            <Row label="RAM" value={`${(d.ram_mb / 1024).toFixed(1)} GB`} />
            <Row label="AVX2" value={d.has_avx2 ? "Yes" : "No"} />
            <Row label="AVX-512" value={d.has_avx512 ? "Yes" : "No"} />
            <Row label="GPU (CUDA)" value={d.gpu_model || "None (CPU only)"} />
          </div>
        </div>

        <div className="bg-white rounded-lg shadow p-4">
          <h2 className="font-semibold mb-3">Software</h2>
          <div className="space-y-2 text-sm">
            <Row label="OS" value={d.os} />
            <Row label="Python" value={d.python_version} />
            <Row label="PyTorch" value={d.pytorch_version} />
            <Row label="Transformers" value={d.transformers_version} />
            <Row label="ONNX Runtime" value={d.onnxruntime_version} />
            <Row label="Optuna" value={d.optuna_version} />
          </div>
        </div>

        <div className="bg-white rounded-lg shadow p-4">
          <h2 className="font-semibold mb-3">Stats</h2>
          <div className="space-y-2 text-sm">
            <Row label="Models Registered" value={d.models_registered} />
            <Row label="Datasets Registered" value={d.datasets_registered} />
            <Row label="Total Jobs" value={d.jobs_total} />
            <Row label="Active Jobs" value={d.jobs_running} />
          </div>
        </div>

        <div className="bg-white rounded-lg shadow p-4">
          <h2 className="font-semibold mb-3">Available Plugins</h2>
          <div className="space-y-2 text-sm">
            {(d.plugins_available || []).map((p) => (
              <div key={p.id} className="flex items-center gap-2">
                <span className={`inline-block w-2 h-2 rounded-full ${p.available ? "bg-green-500" : "bg-red-500"}`} />
                <span>{p.name}</span>
                <code className="text-xs text-gray-400">{p.id}</code>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

function Row({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="flex justify-between">
      <span className="text-gray-500">{label}</span>
      <span className="font-medium">{value}</span>
    </div>
  );
}
