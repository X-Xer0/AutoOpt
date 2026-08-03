import { Routes, Route } from "react-router-dom";
import Dashboard from "./pages/Dashboard";
import NewJobWizard from "./pages/NewJobWizard";
import JobDetails from "./pages/JobDetails";
import ResultsComparison from "./pages/ResultsComparison";
import Registry from "./pages/Registry";
import SystemCapabilities from "./pages/SystemCapabilities";

export default function App() {
  return (
    <div className="min-h-screen">
      <nav className="bg-white shadow-sm border-b">
        <div className="max-w-7xl mx-auto px-4 py-3 flex items-center gap-6">
          <a href="/" className="font-bold text-lg text-indigo-600">
            AutoOpt
          </a>
          <a href="/" className="text-sm text-gray-600 hover:text-gray-900">
            Dashboard
          </a>
          <a href="/jobs/new" className="text-sm text-gray-600 hover:text-gray-900">
            New Job
          </a>
          <a href="/registry" className="text-sm text-gray-600 hover:text-gray-900">
            Registry
          </a>
          <a href="/system" className="text-sm text-gray-600 hover:text-gray-900">
            System
          </a>
        </div>
      </nav>
      <main className="max-w-7xl mx-auto px-4 py-6">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/jobs/new" element={<NewJobWizard />} />
          <Route path="/jobs/:id" element={<JobDetails />} />
          <Route path="/jobs/:id/results" element={<ResultsComparison />} />
          <Route path="/registry" element={<Registry />} />
          <Route path="/system" element={<SystemCapabilities />} />
        </Routes>
      </main>
    </div>
  );
}
