import { useCallback, useEffect, useRef, useState } from "react";
import ProcessingView from "./components/ProcessingView.jsx";
import ResultsView    from "./components/ResultsView.jsx";
import UploadZone     from "./components/UploadZone.jsx";

const POLL_INTERVAL_MS = 2000;

// ── Stage machine: idle → uploading → processing → complete | failed ──────────

export default function App() {
  const [stage,    setStage]    = useState("idle");       // idle | uploading | processing | complete | failed
  const [jobId,    setJobId]    = useState(null);
  const [progress, setProgress] = useState(0);
  const [message,  setMessage]  = useState("");
  const [results,  setResults]  = useState(null);
  const [error,    setError]    = useState(null);

  const pollRef = useRef(null);

  // ── Stop polling ────────────────────────────────────────────────────────────
  const stopPoll = () => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  };

  // ── Poll /api/status ────────────────────────────────────────────────────────
  const startPolling = useCallback((id) => {
    stopPoll();
    pollRef.current = setInterval(async () => {
      try {
        const res  = await fetch(`/api/status/${id}`);
        const data = await res.json();
        setProgress(data.progress ?? 0);
        setMessage(data.message ?? "");

        if (data.status === "complete") {
          stopPoll();
          const r = await fetch(`/api/results/${id}`);
          if (!r.ok) throw new Error(await r.text());
          setResults(await r.json());
          setStage("complete");
        } else if (data.status === "failed") {
          stopPoll();
          setError(data.message || "Analysis failed.");
          setStage("failed");
        }
      } catch (e) {
        stopPoll();
        setError(String(e));
        setStage("failed");
      }
    }, POLL_INTERVAL_MS);
  }, []);

  useEffect(() => () => stopPoll(), []);

  // ── Upload handler ──────────────────────────────────────────────────────────
  const handleUpload = async (file, patientName, subjectHeight) => {
    setStage("uploading");
    setError(null);
    setProgress(0);
    setMessage("Uploading…");

    const form = new FormData();
    form.append("video",          file);
    form.append("patient_name",   patientName);
    form.append("subject_height", String(subjectHeight));

    try {
      const res  = await fetch("/api/analyze", { method: "POST", body: form });
      if (!res.ok) throw new Error(`Upload failed: ${res.status}`);
      const data = await res.json();
      setJobId(data.job_id);
      setStage("processing");
      startPolling(data.job_id);
    } catch (e) {
      setError(String(e));
      setStage("failed");
    }
  };

  const handleReset = () => {
    stopPoll();
    setStage("idle");
    setJobId(null);
    setProgress(0);
    setMessage("");
    setResults(null);
    setError(null);
  };

  // ── Render ──────────────────────────────────────────────────────────────────
  return (
    <div className="min-h-screen bg-white flex flex-col">
      {/* Header */}
      <header className="border-b border-gray-100 px-8 py-4 flex items-center gap-3">
        <div className="w-7 h-7 rounded bg-brand-600 flex items-center justify-center">
          <svg className="w-4 h-4 text-white" fill="currentColor" viewBox="0 0 20 20">
            <path d="M13 7H7v6h6V7z" />
            <path fillRule="evenodd" d="M7 2a1 1 0 012 0v1h2V2a1 1 0 112 0v1h2a2 2 0 012 2v2h1a1 1 0 110 2h-1v2h1a1 1 0 110 2h-1v2a2 2 0 01-2 2h-2v1a1 1 0 11-2 0v-1H9v1a1 1 0 11-2 0v-1H5a2 2 0 01-2-2v-2H2a1 1 0 110-2h1V9H2a1 1 0 010-2h1V5a2 2 0 012-2h2V2zM5 5h10v10H5V5z" clipRule="evenodd" />
          </svg>
        </div>
        <span className="text-base font-semibold text-gray-800 tracking-tight">MotionMD</span>
        <span className="text-xs text-gray-400 ml-1">Gait Analysis</span>
        <span className="ml-auto text-xs text-gray-400 border border-gray-200 rounded px-2 py-0.5">
          Clinical Validation Pending
        </span>
      </header>

      {/* Main */}
      <main className="flex-1 flex flex-col items-center justify-center px-6 py-12">
        {stage === "idle" && (
          <>
            <h1 className="text-2xl font-bold text-gray-900 mb-1">Upload a gait video</h1>
            <p className="text-sm text-gray-500 mb-8 text-center max-w-sm">
              Upload a walking video to compute cadence, stride length, joint angles,
              and asymmetry index.
            </p>
            <UploadZone onSubmit={handleUpload} disabled={false} />
          </>
        )}

        {stage === "uploading" && (
          <>
            <h1 className="text-2xl font-bold text-gray-900 mb-8">Uploading…</h1>
            <ProcessingView progress={0} message="Uploading video…" />
          </>
        )}

        {stage === "processing" && (
          <>
            <h1 className="text-2xl font-bold text-gray-900 mb-8">Analyzing</h1>
            <ProcessingView progress={progress} message={message} />
          </>
        )}

        {stage === "complete" && results && (
          <ResultsView results={results} jobId={jobId} onReset={handleReset} />
        )}

        {stage === "failed" && (
          <div className="max-w-md text-center space-y-4">
            <p className="text-red-600 font-medium">Analysis failed</p>
            <p className="text-sm text-gray-500 font-mono whitespace-pre-wrap">{error}</p>
            <button
              onClick={handleReset}
              className="rounded bg-brand-600 px-5 py-2 text-sm font-semibold text-white
                         hover:bg-brand-700 transition-colors"
            >
              Try again
            </button>
          </div>
        )}
      </main>
    </div>
  );
}
