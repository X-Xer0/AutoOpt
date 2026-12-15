import { Link, Route, Routes } from "react-router-dom";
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
          <Link to="/" className="font-bold text-lg text-indigo-600">
            AutoOpt
          </Link>
          <Link to="/" className="text-sm text-gray-600 hover:text-gray-900">
            Dashboard
          </Link>
          <Link to="/jobs/new" className="text-sm text-gray-600 hover:text-gray-900">
            New Job
          </Link>
          <Link to="/registry" className="text-sm text-gray-600 hover:text-gray-900">
            Registry
          </Link>
          <Link to="/system" className="text-sm text-gray-600 hover:text-gray-900">
            System
          </Link>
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
          <Route path="*" element={<div className="text-gray-500">Page not found. <Link to="/" className="text-indigo-600 hover:underline">Go to Dashboard</Link></div>} />
        </Routes>
      </main>
    </div>
  );
}
