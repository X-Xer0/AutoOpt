import { useState, useRef } from "react";
import { useModels, useRegisterModel, useDatasets, useRegisterDataset, useUploadModel } from "../hooks/useApi";

export default function Registry() {
  const [tab, setTab] = useState<"models" | "datasets">("models");
  const models = useModels();
  const datasets = useDatasets();
  const registerModel = useRegisterModel();
  const registerDataset = useRegisterDataset();
  const uploadModel = useUploadModel();

  const [newModel, setNewModel] = useState("");
  const [newDataset, setNewDataset] = useState("");
  const [datasetTextColumn, setDatasetTextColumn] = useState("sentence");
  const [datasetLabelColumn, setDatasetLabelColumn] = useState("label");
  const [msg, setMsg] = useState("");

  const [uploadName, setUploadName] = useState("");
  const [modelFile, setModelFile] = useState<File | null>(null);
  const [configFile, setConfigFile] = useState<File | null>(null);
  const [tokenizerFile, setTokenizerFile] = useState<File | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const handleRegisterModel = async () => {
    if (!newModel) return;
    try { setMsg(""); await registerModel.mutateAsync(newModel); setMsg(`"${newModel}" registered!`); setNewModel(""); }
    catch (e: unknown) { setMsg(e instanceof Error ? e.message : "Error"); }
  };

  const handleRegisterDataset = async () => {
    if (!newDataset) return;
    try {
      setMsg("");
      await registerDataset.mutateAsync({ name: newDataset.split("/").pop() || newDataset, hf_dataset_id: newDataset, text_column: datasetTextColumn || "sentence", label_column: datasetLabelColumn || "label", max_sequence_length: 128 });
      setMsg(`"${newDataset}" registered!`); setNewDataset("");
    } catch (e: unknown) { setMsg(e instanceof Error ? e.message : "Error"); }
  };

  const handleUpload = async () => {
    if (!modelFile || !uploadName) {
      setMsg("Please provide a name and select a .safetensors model file.");
      return;
    }
    try {
      setMsg("");
      await uploadModel.mutateAsync({ name: uploadName, modelFile, configFile: configFile || undefined, tokenizerFile: tokenizerFile || undefined });
      setMsg(`"${uploadName}" uploaded!`);
      setUploadName(""); setModelFile(null); setConfigFile(null); setTokenizerFile(null);
      if (fileRef.current) fileRef.current.value = "";
    } catch (e: unknown) { setMsg(e instanceof Error ? e.message : "Upload failed"); }
  };

  return (
    <div>
      <h1 className="text-2xl font-bold mb-4">Registry</h1>

      <div className="flex gap-4 mb-4">
        <button onClick={() => setTab("models")} className={`px-4 py-2 rounded text-sm font-medium ${tab === "models" ? "bg-indigo-600 text-white" : "bg-gray-100 text-gray-700"}`}>Models</button>
        <button onClick={() => setTab("datasets")} className={`px-4 py-2 rounded text-sm font-medium ${tab === "datasets" ? "bg-indigo-600 text-white" : "bg-gray-100 text-gray-700"}`}>Datasets</button>
      </div>

      {msg && (
        <div className={`text-sm px-4 py-3 rounded mb-4 ${msg.includes("failed") || msg.includes("Error") ? "bg-red-50 text-red-700" : "bg-green-50 text-green-700"}`}>
          {msg}
        </div>
      )}

      {tab === "models" && (
        <div className="space-y-6">
          <div className="bg-white rounded-lg shadow p-4">
            <h2 className="font-semibold mb-3">Register from Hugging Face</h2>
            <div className="flex gap-2">
              <input type="text" value={newModel} onChange={(e) => setNewModel(e.target.value)} placeholder="e.g. bert-base-uncased" className="flex-1 border rounded px-3 py-2 text-sm" />
              <button onClick={handleRegisterModel} disabled={registerModel.isPending} className="px-4 py-2 bg-indigo-600 text-white rounded text-sm hover:bg-indigo-700 disabled:opacity-50">
                {registerModel.isPending ? "..." : "Register"}
              </button>
            </div>
          </div>

          <div className="bg-white rounded-lg shadow p-4">
            <h2 className="font-semibold mb-3">Upload from Your Computer</h2>
            <p className="text-xs text-gray-500 mb-3">
              Upload a .safetensors model file along with optional config.json and tokenizer.json files.
            </p>
            <div className="space-y-3">
              <div>
                <label className="block text-sm font-medium mb-1">Model Name</label>
                <input type="text" value={uploadName} onChange={(e) => setUploadName(e.target.value)} placeholder="My Fine-tuned Model" className="w-full border rounded px-3 py-2 text-sm" />
              </div>
              <div>
                <label className="block text-sm font-medium mb-1">Model File (.safetensors) *</label>
                <input ref={fileRef} type="file" accept=".safetensors" onChange={(e) => setModelFile(e.target.files?.[0] || null)} className="w-full text-sm" />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-sm font-medium mb-1">Config (config.json)</label>
                  <input type="file" accept=".json" onChange={(e) => setConfigFile(e.target.files?.[0] || null)} className="w-full text-sm" />
                </div>
                <div>
                  <label className="block text-sm font-medium mb-1">Tokenizer (tokenizer.json)</label>
                  <input type="file" accept=".json" onChange={(e) => setTokenizerFile(e.target.files?.[0] || null)} className="w-full text-sm" />
                </div>
              </div>
              <button onClick={handleUpload} disabled={uploadModel.isPending || !modelFile} className="px-4 py-2 bg-green-600 text-white rounded text-sm hover:bg-green-700 disabled:opacity-50">
                {uploadModel.isPending ? "Uploading..." : "Upload Model"}
              </button>
            </div>
          </div>

          <div className="bg-white rounded-lg shadow p-4">
            <h2 className="font-semibold mb-3">Registered Models ({models.data?.length || 0})</h2>
            {models.isLoading && <p className="text-gray-500 text-sm">Loading...</p>}
            {models.data && models.data.length === 0 && <p className="text-gray-500 text-sm">No models registered yet.</p>}
            {models.data && models.data.length > 0 && (
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b text-left text-gray-500">
                      <th className="py-2 pr-3">HF Model ID</th><th className="py-2 pr-3">Architecture</th><th className="py-2 pr-3">Parameters</th><th className="py-2">Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {models.data.map((m) => (
                      <tr key={m.id} className="border-b">
                        <td className="py-2 pr-3 font-mono text-xs">{m.hf_model_id}</td>
                        <td className="py-2 pr-3">{m.architecture}</td>
                        <td className="py-2 pr-3">{m.num_parameters ? `${(m.num_parameters / 1_000_000).toFixed(1)}M` : "--"}</td>
                        <td className="py-2"><span className={`px-2 py-0.5 rounded text-xs font-medium ${m.status === "VALID" ? "bg-green-100 text-green-800" : "bg-yellow-100 text-yellow-800"}`}>{m.status}</span></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}

      {tab === "datasets" && (
        <div className="bg-white rounded-lg shadow p-4">
          <h2 className="font-semibold mb-3">Register Dataset</h2>
          <div className="flex gap-2 mb-4">
            <input type="text" value={newDataset} onChange={(e) => setNewDataset(e.target.value)} placeholder="e.g. glue (SST-2)" className="flex-1 border rounded px-3 py-2 text-sm" aria-label="Dataset ID" />
            <input type="text" value={datasetTextColumn} onChange={(e) => setDatasetTextColumn(e.target.value)} placeholder="text column" className="w-36 border rounded px-3 py-2 text-sm" aria-label="Text column" />
            <input type="text" value={datasetLabelColumn} onChange={(e) => setDatasetLabelColumn(e.target.value)} placeholder="label column" className="w-36 border rounded px-3 py-2 text-sm" aria-label="Label column" />
            <button onClick={handleRegisterDataset} disabled={registerDataset.isPending} className="px-4 py-2 bg-indigo-600 text-white rounded text-sm hover:bg-indigo-700 disabled:opacity-50">
              {registerDataset.isPending ? "..." : "Register"}
            </button>
          </div>
          <p className="text-xs text-gray-500 mb-4">Text/label column names must match the dataset schema (validated when a job runs).</p>
          <h3 className="font-semibold text-sm mb-2">Registered Datasets ({datasets.data?.length || 0})</h3>
          {datasets.isLoading && <p className="text-gray-500 text-sm">Loading...</p>}
          {datasets.data && datasets.data.length === 0 && <p className="text-gray-500 text-sm">No datasets registered yet.</p>}
          {datasets.data && datasets.data.length > 0 && (
            <table className="w-full text-sm">
              <thead><tr className="border-b text-left text-gray-500"><th className="py-2 pr-3">Name</th><th className="py-2 pr-3">Source</th><th className="py-2">Status</th></tr></thead>
              <tbody>
                {datasets.data.map((d) => (
                  <tr key={d.id} className="border-b"><td className="py-2 pr-3 font-mono text-xs">{d.name}</td><td className="py-2 pr-3">{d.hf_dataset_id || "HF Hub"}</td><td className="py-2"><span className={`px-2 py-0.5 rounded text-xs font-medium ${d.status === "VALID" ? "bg-green-100 text-green-800" : "bg-yellow-100 text-yellow-800"}`}>{d.status}</span></td></tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}
    </div>
  );
}
