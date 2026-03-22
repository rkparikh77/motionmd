export default function ProcessingView({ progress, message }) {
  const pct = Math.max(0, Math.min(100, progress));

  return (
    <div className="w-full max-w-xl space-y-4">
      <p className="text-sm font-medium text-gray-600">{message || "Processing…"}</p>

      {/* Track */}
      <div className="h-3 w-full rounded-full bg-gray-100 overflow-hidden">
        <div
          className="h-full rounded-full bg-brand-600 transition-all duration-500"
          style={{ width: `${pct}%` }}
        />
      </div>

      <p className="text-xs text-gray-400 text-right">{pct}%</p>

      <p className="text-xs text-gray-400 text-center">
        This may take a minute depending on video length.
      </p>
    </div>
  );
}
