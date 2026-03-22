import {
  Bar, BarChart, CartesianGrid, Cell,
  Legend, Line, LineChart,
  ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";

// ── Palette ───────────────────────────────────────────────────────────────────

const BLUE   = "#2563EB";
const SLATE  = "#64748B";
const GREEN  = "#16A34A";
const YELLOW = "#D97706";
const RED    = "#DC2626";

function aiColor(ai) {
  if (ai < 5)  return GREEN;
  if (ai < 15) return YELLOW;
  return RED;
}

// ── Metric card ───────────────────────────────────────────────────────────────

function MetricCard({ label, value, unit, accent }) {
  return (
    <div className="rounded-lg border border-gray-200 bg-white p-5 shadow-sm">
      <p className="text-xs font-medium uppercase tracking-wide text-gray-400">{label}</p>
      <p className="mt-1 text-3xl font-bold" style={{ color: accent || BLUE }}>
        {value}
      </p>
      <p className="text-xs text-gray-400 mt-0.5">{unit}</p>
    </div>
  );
}

// ── Chart panel wrapper ───────────────────────────────────────────────────────

function ChartPanel({ title, children }) {
  return (
    <div className="rounded-lg border border-gray-200 bg-white p-5 shadow-sm">
      <h3 className="text-sm font-semibold text-gray-700 mb-4">{title}</h3>
      {children}
    </div>
  );
}

// ── Hip / knee angles chart ───────────────────────────────────────────────────

function AnglesChart({ data }) {
  if (!data || data.length === 0)
    return <p className="text-xs text-gray-400">No angle data available.</p>;

  return (
    <ResponsiveContainer width="100%" height={260}>
      <LineChart data={data} margin={{ top: 4, right: 16, left: 0, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#F1F5F9" />
        <XAxis
          dataKey="time_s"
          tickFormatter={(v) => `${v}s`}
          tick={{ fontSize: 10, fill: SLATE }}
          label={{ value: "Time (s)", position: "insideBottomRight", offset: -4, fontSize: 10 }}
        />
        <YAxis
          unit="°"
          domain={[0, 200]}
          tick={{ fontSize: 10, fill: SLATE }}
        />
        <Tooltip
          formatter={(v, name) => [`${v}°`, name.replace(/_/g, " ")]}
          labelFormatter={(v) => `${v}s`}
          contentStyle={{ fontSize: 11 }}
        />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        <Line type="monotone" dataKey="left_hip"   stroke={BLUE}  dot={false} strokeWidth={1.5} name="Left hip" />
        <Line type="monotone" dataKey="right_hip"  stroke={SLATE} dot={false} strokeWidth={1.5} name="Right hip" strokeDasharray="4 2" />
        <Line type="monotone" dataKey="left_knee"  stroke="#60A5FA" dot={false} strokeWidth={1.5} name="Left knee" />
        <Line type="monotone" dataKey="right_knee" stroke="#94A3B8" dot={false} strokeWidth={1.5} name="Right knee" strokeDasharray="4 2" />
      </LineChart>
    </ResponsiveContainer>
  );
}

// ── Stride length bar chart ───────────────────────────────────────────────────

function StrideLengthChart({ strideLength }) {
  const { left_mean, right_mean, asymmetry_index } = strideLength;
  const data = [
    { side: "Left",  length: left_mean },
    { side: "Right", length: right_mean },
  ];

  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={data} margin={{ top: 16, right: 16, left: 0, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#F1F5F9" vertical={false} />
        <XAxis dataKey="side" tick={{ fontSize: 11, fill: SLATE }} />
        <YAxis
          unit=" m"
          tick={{ fontSize: 10, fill: SLATE }}
          domain={[0, Math.max(left_mean, right_mean) * 1.35]}
        />
        <Tooltip
          formatter={(v) => [`${v.toFixed(3)} m`]}
          contentStyle={{ fontSize: 11 }}
        />
        <ReferenceLine
          y={Math.max(left_mean, right_mean)}
          stroke={aiColor(asymmetry_index)}
          strokeDasharray="4 2"
          label={{
            value: `AI ${asymmetry_index.toFixed(1)}%`,
            fill: aiColor(asymmetry_index),
            fontSize: 11,
            position: "right",
          }}
        />
        <Bar dataKey="length" radius={[4, 4, 0, 0]} maxBarSize={60}>
          <Cell fill={BLUE}  />
          <Cell fill={SLATE} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

// ── Rolling cadence chart ─────────────────────────────────────────────────────

function CadenceChart({ data }) {
  if (!data || data.length === 0)
    return <p className="text-xs text-gray-400">Insufficient strides for rolling cadence.</p>;

  const mean = data.reduce((s, d) => s + d.cadence, 0) / data.length;

  return (
    <ResponsiveContainer width="100%" height={220}>
      <LineChart data={data} margin={{ top: 4, right: 16, left: 0, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#F1F5F9" />
        <XAxis
          dataKey="time_s"
          tickFormatter={(v) => `${v}s`}
          tick={{ fontSize: 10, fill: SLATE }}
          label={{ value: "Time (s)", position: "insideBottomRight", offset: -4, fontSize: 10 }}
        />
        <YAxis
          unit=" spm"
          tick={{ fontSize: 10, fill: SLATE }}
          domain={["auto", "auto"]}
        />
        <Tooltip
          formatter={(v) => [`${v} steps/min`, "Cadence"]}
          labelFormatter={(v) => `${v}s`}
          contentStyle={{ fontSize: 11 }}
        />
        <ReferenceLine
          y={mean}
          stroke={SLATE}
          strokeDasharray="4 2"
          label={{ value: `Mean ${mean.toFixed(0)}`, fill: SLATE, fontSize: 10, position: "right" }}
        />
        <Line
          type="monotone"
          dataKey="cadence"
          stroke={BLUE}
          dot={{ r: 2, fill: BLUE }}
          strokeWidth={2}
          name="Cadence"
        />
      </LineChart>
    </ResponsiveContainer>
  );
}

// ── Main results view ─────────────────────────────────────────────────────────

export default function ResultsView({ results, jobId, onReset }) {
  const { cadence, stride_length, step_width, total_heel_strikes, angle_data, cadence_rolling } = results;
  const avgStride = ((stride_length.left_mean + stride_length.right_mean) / 2).toFixed(3);

  return (
    <div className="w-full max-w-5xl space-y-6">
      {/* Action bar */}
      <div className="flex items-center justify-between">
        <h2 className="text-lg font-semibold text-gray-800">Analysis Results</h2>
        <div className="flex gap-3">
          <a
            href={`/api/report/${jobId}`}
            download
            className="inline-flex items-center gap-1.5 rounded border border-brand-600 px-4 py-2
                       text-sm font-medium text-brand-600 hover:bg-brand-50 transition-colors"
          >
            <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                d="M12 10v6m0 0l-3-3m3 3l3-3m2 8H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
            </svg>
            Download PDF Report
          </a>
          <button
            onClick={onReset}
            className="rounded border border-gray-300 px-4 py-2 text-sm font-medium
                       text-gray-600 hover:bg-gray-50 transition-colors"
          >
            New Analysis
          </button>
        </div>
      </div>

      {/* Summary cards */}
      <div className="grid grid-cols-3 gap-4">
        <MetricCard
          label="Cadence"
          value={cadence.toFixed(1)}
          unit="steps / min"
        />
        <MetricCard
          label="Avg Stride Length"
          value={avgStride}
          unit={`m  ·  ${total_heel_strikes} heel strikes`}
        />
        <MetricCard
          label="Asymmetry Index"
          value={`${stride_length.asymmetry_index.toFixed(1)}%`}
          unit={
            stride_length.asymmetry_index < 5  ? "Normal (< 5%)"  :
            stride_length.asymmetry_index < 15 ? "Moderate (5-15%)" : "High (> 15%)"
          }
          accent={aiColor(stride_length.asymmetry_index)}
        />
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <ChartPanel title="Hip & Knee Angles">
          <AnglesChart data={angle_data} />
        </ChartPanel>

        <ChartPanel title="Stride Length by Side">
          <StrideLengthChart strideLength={stride_length} />
          <p className="text-xs text-gray-400 mt-2 text-center">
            Left {stride_length.left_mean.toFixed(3)} m &nbsp;·&nbsp; Right {stride_length.right_mean.toFixed(3)} m
          </p>
        </ChartPanel>
      </div>

      <ChartPanel title="Rolling Cadence — 10-stride window">
        <CadenceChart data={cadence_rolling} />
      </ChartPanel>

      {/* Disclaimer */}
      <p className="text-xs text-gray-400 text-center border-t border-gray-100 pt-4">
        MotionMD — Clinical Validation Pending. Results are not intended for diagnostic use.
      </p>
    </div>
  );
}
