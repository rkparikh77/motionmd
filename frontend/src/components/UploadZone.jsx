import { useCallback, useState } from "react";
import { useDropzone } from "react-dropzone";

const ACCEPTED = { "video/*": [".mp4", ".mov", ".avi", ".mkv"] };

export default function UploadZone({ onSubmit, disabled }) {
  const [file, setFile]     = useState(null);
  const [name, setName]     = useState("");
  const [height, setHeight] = useState("1.75");

  const onDrop = useCallback((accepted) => {
    if (accepted.length > 0) setFile(accepted[0]);
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: ACCEPTED,
    maxFiles: 1,
    disabled,
  });

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!file) return;
    onSubmit(file, name || "Unknown", parseFloat(height) || 1.75);
  };

  return (
    <form onSubmit={handleSubmit} className="w-full max-w-xl space-y-5">
      {/* Drop zone */}
      <div
        {...getRootProps()}
        className={[
          "flex flex-col items-center justify-center rounded-lg border-2 border-dashed",
          "h-44 cursor-pointer transition-colors",
          isDragActive
            ? "border-brand-600 bg-brand-50"
            : "border-gray-300 bg-gray-50 hover:border-brand-500 hover:bg-brand-50",
          disabled && "opacity-40 pointer-events-none",
        ].join(" ")}
      >
        <input {...getInputProps()} />
        <svg className="w-10 h-10 text-gray-400 mb-2" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5}
            d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
        </svg>
        {file ? (
          <p className="text-sm font-medium text-brand-700">{file.name}</p>
        ) : (
          <>
            <p className="text-sm font-medium text-gray-600">
              {isDragActive ? "Drop the video here" : "Drag & drop a video, or click to browse"}
            </p>
            <p className="text-xs text-gray-400 mt-1">MP4, MOV, AVI, MKV</p>
          </>
        )}
      </div>

      {/* Patient info */}
      <div className="grid grid-cols-2 gap-4">
        <div>
          <label className="block text-xs font-medium text-gray-500 mb-1">
            Patient name <span className="text-gray-400">(optional)</span>
          </label>
          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="e.g. John Doe"
            className="w-full rounded border border-gray-300 px-3 py-2 text-sm
                       focus:outline-none focus:ring-2 focus:ring-brand-500"
          />
        </div>
        <div>
          <label className="block text-xs font-medium text-gray-500 mb-1">
            Subject height (m)
          </label>
          <input
            type="number"
            value={height}
            onChange={(e) => setHeight(e.target.value)}
            min="1.0" max="2.5" step="0.01"
            className="w-full rounded border border-gray-300 px-3 py-2 text-sm
                       focus:outline-none focus:ring-2 focus:ring-brand-500"
          />
        </div>
      </div>

      <button
        type="submit"
        disabled={!file || disabled}
        className="w-full rounded bg-brand-600 py-2.5 text-sm font-semibold text-white
                   hover:bg-brand-700 disabled:opacity-40 disabled:cursor-not-allowed
                   transition-colors"
      >
        Start Analysis
      </button>
    </form>
  );
}
