import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useModels, useRegisterModel, useDatasets, useRegisterDataset, useHardwareProfiles, useCreateJob, usePreviewJob } from "../hooks/useApi";

const OBJECTIVES = [
  { value: "smallest", label: "Smallest Size" },
  { value: "fastest", label: "Fastest (Lowest Latency)" },
  { value: "lowest_memory", label: "Lowest Memory" },
  { value: "best_quality_under_limit", label: "Best Quality Under Limits" },
  { value: "balanced", label: "Balanced Trade-off" },
];

export default function NewJobWizard() {
  const navigate = useNavigate();
  const [step, setStep] = useState(0);
  const [modelId, setModelId] = useState("");
  const [dataset, setDataset] = useState("");
  const [hardwareId, setHardwareId] = useState("");
  const [objective, setObjective] = useState("balanced");
  const [maxSize, setMaxSize] = useState(200);
  const [minQuality, setMinQuality] = useState(85);
  const [error, setError] = useState("");

  const models = useModels();
  const registerModel = useRegisterModel();
  const datasets = useDatasets();
  const registerDataset = useRegisterDataset();
  const hardware = useHardwareProfiles();
  const createJob = useCreateJob();
  const previewJob = usePreviewJob();

  const [newModelId, setNewModelId] = useState("");
  const [newDatasetId, setNewDatasetId] = useState("");

  // Auto-select the auto-detected/first hardware profile so the wizard
  // cannot dead-end when profiles exist but none is chosen yet.
  useEffect(() => {
    if (!hardwareId && hardware.data && hardware.data.length > 0) {
      const preferred = hardware.data.find((h) => h.is_auto_detected) ?? hardware.data[0];
      setHardwareId(preferred.id);
    }
  }, [hardware.data, hardwareId]);

  const handleRegisterModel = async () => {
    if (!newModelId) return;
    try {
      setError("");
      const m = await registerModel.mutateAsync(newModelId);
      setModelId(m.id);
      setNewModelId("");
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Failed to register model");
    }
  };

  const handleRegisterDataset = async () => {
    if (!newDatasetId) return;
    try {
      setError("");
      const d = await registerDataset.mutateAsync({
        name: newDatasetId.split("/").pop() || newDatasetId,
        hf_dataset_id: newDatasetId,
        text_column: "sentence",
        label_column: "label",
        max_sequence_length: 128,
      });
      setDataset(d.id);
      setNewDatasetId("");
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Failed to register dataset");
    }
  };

  const handlePreview = async () => {
    try {
      setError("");
      await previewJob.mutateAsync({
        model_id: modelId,
        dataset_id: dataset,
        hardware_profile_id: hardwareId,
        objective,
        constraints: { max_size_mb: maxSize, min_quality_retention_pct: minQuality },
      });
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Preview failed");
    }
  };

  const handleSubmit = async () => {
    try {
      setError("");
      const job = await createJob.mutateAsync({
        model_id: modelId,
        dataset_id: dataset,
        hardware_profile_id: hardwareId,
        objective,
        constraints: { max_size_mb: maxSize, min_quality_retention_pct: minQuality },
        experiment_budget: { max_candidates: 8, max_wallclock_minutes: 10 },
        search_mode: "preset",
      });
      navigate(`/jobs/${job.id}`);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Failed to create job");
    }
  };

  const steps = [
    { title: "Model", desc: "Select or register a model" },
    { title: "Dataset", desc: "Select or register a dataset" },
    { title: "Hardware", desc: "Pick target hardware" },
    { title: "Constraints", desc: "Set limits & objective" },
    { title: "Review", desc: "Confirm & launch" },
  ];

  return (
    <div>
      <h1 className="text-2xl font-bold mb-4">New Optimization Job</h1>

      <div className="flex gap-2 mb-6">
        {steps.map((s, i) => (
          <div
            key={i}
            className={`flex-1 text-center px-2 py-2 rounded text-sm font-medium ${
              i === step ? "bg-indigo-600 text-white" : i < step ? "bg-green-100 text-green-800" : "bg-gray-100 text-gray-500"
            }`}
          >
            {i + 1}. {s.title}
          </div>
        ))}
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded mb-4 text-sm">
          {error}
          <button onClick={() => setError("")} className="float-right font-bold">&times;</button>
        </div>
      )}

      <div className="bg-white rounded-lg shadow p-6">

        {step === 0 && (
          <div>
            <h2 className="text-lg font-semibold mb-3">Step 1: Choose Model</h2>
            <p className="text-sm text-gray-500 mb-4">
              Select a registered model or register a new one from Hugging Face.
            </p>

            {models.data && models.data.length > 0 && (
              <div className="mb-4">
                <label className="block text-sm font-medium mb-1">Registered Models</label>
                <select
                  value={modelId}
                  onChange={(e) => setModelId(e.target.value)}
                  className="w-full border rounded px-3 py-2 text-sm"
                >
                  <option value="">-- Select a model --</option>
                  {models.data.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.hf_model_id} ({m.num_parameters?.toLocaleString()} params)
                    </option>
                  ))}
                </select>
              </div>
            )}

            <div className="border-t pt-4">
              <label className="block text-sm font-medium mb-1">Register New Model (HF ID)</label>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={newModelId}
                  onChange={(e) => setNewModelId(e.target.value)}
                  placeholder="e.g. textattack/bert-base-uncased-SST-2"
                  className="flex-1 border rounded px-3 py-2 text-sm"
                />
                <button
                  onClick={handleRegisterModel}
                  disabled={registerModel.isPending}
                  className="px-4 py-2 bg-indigo-600 text-white rounded text-sm hover:bg-indigo-700 disabled:opacity-50"
                >
                  {registerModel.isPending ? "Loading..." : "Register"}
                </button>
              </div>
            </div>

            <div className="mt-6 flex justify-end gap-3">
              <button
                onClick={() => setStep(1)}
                disabled={!modelId}
                className="px-4 py-2 bg-indigo-600 text-white rounded text-sm hover:bg-indigo-700 disabled:opacity-50"
              >
                Next
              </button>
            </div>
          </div>
        )}

        {step === 1 && (
          <div>
            <h2 className="text-lg font-semibold mb-3">Step 2: Choose Dataset</h2>
            <p className="text-sm text-gray-500 mb-4">
              Select a registered dataset or register one from Hugging Face.
            </p>

            {datasets.data && datasets.data.length > 0 && (
              <div className="mb-4">
                <label className="block text-sm font-medium mb-1">Registered Datasets</label>
                <select
                  value={dataset}
                  onChange={(e) => setDataset(e.target.value)}
                  className="w-full border rounded px-3 py-2 text-sm"
                >
                  <option value="">-- Select a dataset --</option>
                  {datasets.data.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} {d.hf_dataset_id ? `(${d.hf_dataset_id})` : ""}
                    </option>
                  ))}
                </select>
              </div>
            )}

            <div className="border-t pt-4">
              <label className="block text-sm font-medium mb-1">Register New Dataset (HF ID)</label>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={newDatasetId}
                  onChange={(e) => setNewDatasetId(e.target.value)}
                  placeholder="e.g. glue (use SST-2 config)"
                  className="flex-1 border rounded px-3 py-2 text-sm"
                />
                <button
                  onClick={handleRegisterDataset}
                  disabled={registerDataset.isPending}
                  className="px-4 py-2 bg-indigo-600 text-white rounded text-sm hover:bg-indigo-700 disabled:opacity-50"
                >
                  {registerDataset.isPending ? "Loading..." : "Register"}
                </button>
              </div>
            </div>

            <div className="mt-6 flex justify-between">
              <button onClick={() => setStep(0)} className="px-4 py-2 border rounded text-sm">Back</button>
              <button
                onClick={() => setStep(2)}
                disabled={!dataset}
                className="px-4 py-2 bg-indigo-600 text-white rounded text-sm hover:bg-indigo-700 disabled:opacity-50"
              >
                Next
              </button>
            </div>
          </div>
        )}

        {step === 2 && (
          <div>
            <h2 className="text-lg font-semibold mb-3">Step 3: Target Hardware</h2>
            <p className="text-sm text-gray-500 mb-4">Select the hardware profile to benchmark against.</p>

            {hardware.data && hardware.data.length > 0 && (
              <div className="space-y-2">
                {hardware.data.map((hw) => (
                  <label
                    key={hw.id}
                    className={`block border rounded-lg p-3 cursor-pointer hover:border-indigo-400 ${
                      hardwareId === hw.id ? "border-indigo-500 bg-indigo-50" : "border-gray-200"
                    }`}
                  >
                    <input
                      type="radio"
                      name="hardware"
                      value={hw.id}
                      checked={hardwareId === hw.id}
                      onChange={() => setHardwareId(hw.id)}
                      className="mr-2"
                    />
                    <span className="font-medium">{hw.name}</span>
                    <span className="text-sm text-gray-500 ml-2">
                      {hw.cpu_cores} cores, {hw.ram_mb}MB RAM{!hw.has_gpu ? " (CPU only)" : ""}
                    </span>
                  </label>
                ))}
              </div>
            )}

            {(!hardware.data || hardware.data.length === 0) && (
              <p className="text-gray-500">No hardware profiles found. The local CPU profile will be auto-detected at launch.</p>
            )}

            <div className="mt-6 flex justify-between">
              <button onClick={() => setStep(1)} className="px-4 py-2 border rounded text-sm">Back</button>
              <button
                onClick={() => setStep(3)}
                disabled={!hardwareId}
                className="px-4 py-2 bg-indigo-600 text-white rounded text-sm hover:bg-indigo-700 disabled:opacity-50"
              >
                Next
              </button>
            </div>
          </div>
        )}

        {step === 3 && (
          <div>
            <h2 className="text-lg font-semibold mb-3">Step 4: Constraints & Objective</h2>
            <p className="text-sm text-gray-500 mb-4">Define what matters for your use case.</p>

            <div className="space-y-4">
              <div>
                <label className="block text-sm font-medium mb-1">Optimization Objective</label>
                <select
                  value={objective}
                  onChange={(e) => setObjective(e.target.value)}
                  className="w-full border rounded px-3 py-2 text-sm"
                >
                  {OBJECTIVES.map((o) => (
                    <option key={o.value} value={o.value}>{o.label}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-sm font-medium mb-1">
                  Max Model Size: {maxSize} MB
                </label>
                <input
                  type="range"
                  min={10}
                  max={500}
                  value={maxSize}
                  onChange={(e) => setMaxSize(Number(e.target.value))}
                  className="w-full"
                />
                <div className="flex justify-between text-xs text-gray-400">
                  <span>10 MB</span><span>500 MB</span>
                </div>
              </div>
              <div>
                <label className="block text-sm font-medium mb-1">
                  Min Quality Retention: {minQuality}%
                </label>
                <input
                  type="range"
                  min={50}
                  max={100}
                  value={minQuality}
                  onChange={(e) => setMinQuality(Number(e.target.value))}
                  className="w-full"
                />
                <div className="flex justify-between text-xs text-gray-400">
                  <span>50%</span><span>100%</span>
                </div>
              </div>
            </div>

            <div className="mt-6 flex justify-between">
              <button onClick={() => setStep(2)} className="px-4 py-2 border rounded text-sm">Back</button>
              <button onClick={() => setStep(4)} className="px-4 py-2 bg-indigo-600 text-white rounded text-sm hover:bg-indigo-700">
                Review
              </button>
            </div>
          </div>
        )}

        {step === 4 && (
          <div>
            <h2 className="text-lg font-semibold mb-3">Step 5: Review & Launch</h2>

            <div className="bg-gray-50 rounded-lg p-4 mb-4 text-sm space-y-2">
              <div><strong>Model:</strong> {models.data?.find((m) => m.id === modelId)?.hf_model_id || modelId}</div>
              <div><strong>Dataset:</strong> {datasets.data?.find((d) => d.id === dataset)?.name || dataset}</div>
              <div><strong>Hardware:</strong> {hardware.data?.find((h) => h.id === hardwareId)?.name || hardwareId}</div>
              <div><strong>Objective:</strong> {objective.replace(/_/g, " ")}</div>
              <div><strong>Max Size:</strong> {maxSize} MB</div>
              <div><strong>Min Quality:</strong> {minQuality}%</div>
              <div><strong>Techniques:</strong> Auto (all compatible plugins will be tried)</div>
            </div>

            {previewJob.data && (
              <div className="bg-blue-50 border border-blue-200 rounded-lg p-4 mb-4">
                <h3 className="font-semibold text-sm mb-2">Planned Candidates ({previewJob.data.total})</h3>
                <ul className="text-sm space-y-1">
                  {previewJob.data.candidates.slice(0, 6).map((c, i) => (
                    <li key={i} className="text-blue-800">
                      {c.name}
                      <span className="text-blue-500 text-xs ml-2">{c.description}</span>
                    </li>
                  ))}
                  {previewJob.data.total > 6 && (
                    <li className="text-blue-500 text-xs">... and {previewJob.data.total - 6} more</li>
                  )}
                </ul>
              </div>
            )}

            <div className="mt-6 flex justify-between">
              <button onClick={() => setStep(3)} className="px-4 py-2 border rounded text-sm">Back</button>
              <div className="flex gap-2">
                <button
                  onClick={handlePreview}
                  disabled={previewJob.isPending}
                  className="px-4 py-2 border border-indigo-300 text-indigo-700 rounded text-sm hover:bg-indigo-50 disabled:opacity-50"
                >
                  {previewJob.isPending ? "Previewing..." : "Preview Plan"}
                </button>
                <button
                  onClick={handleSubmit}
                  disabled={createJob.isPending}
                  className="px-4 py-2 bg-green-600 text-white rounded text-sm hover:bg-green-700 disabled:opacity-50"
                >
                  {createJob.isPending ? "Creating..." : "Launch Job"}
                </button>
              </div>
            </div>
          </div>
        )}

      </div>
    </div>
  );
}
