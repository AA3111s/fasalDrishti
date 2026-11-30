import React from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
} from 'recharts';

const DEFAULT_SERIES = [
  { date: 'Jun 15', ndvi: 0.18, vh: -17.8, stage: 'Sowing' },
  { date: 'Jun 30', ndvi: 0.27, vh: -16.4 },
  { date: 'Jul 15', ndvi: 0.44, vh: -14.7, stage: 'Vegetative' },
  { date: 'Jul 30', ndvi: 0.61, vh: -13.2 },
  { date: 'Aug 15', ndvi: 0.74, vh: -11.9, stage: 'Flowering' },
  { date: 'Aug 30', ndvi: 0.78, vh: -11.4 },
  { date: 'Sep 15', ndvi: 0.69, vh: -12.1, stage: 'Pod Filling' },
  { date: 'Sep 30', ndvi: 0.51, vh: -13.8 },
  { date: 'Oct 15', ndvi: 0.31, vh: -15.9, stage: 'Harvest' },
  { date: 'Oct 30', ndvi: 0.21, vh: -17.2 },
];

const DEFAULT_STAGES = [
  { date: 'Jun 15', label: 'Sowing' },
  { date: 'Jul 15', label: 'Vegetative' },
  { date: 'Aug 15', label: 'Flowering' },
  { date: 'Sep 15', label: 'Pod Filling' },
  { date: 'Oct 15', label: 'Harvest' },
];

function CustomTooltip({ active, payload, label }) {
  if (!active || !payload || !payload.length) return null;

  const point = payload[0]?.payload;

  return (
    <div className="bg-white border border-gray-200 rounded-lg shadow-md p-3 text-xs space-y-1">
      <p className="font-semibold text-gray-800">{label}</p>
      {point?.stage && (
        <p className="text-kharif-700 font-medium">Stage: {point.stage}</p>
      )}
      {payload.map((entry) => (
        <p key={entry.dataKey} className="flex items-center justify-between gap-4" style={{ color: entry.color }}>
          <span>{entry.name}:</span>
          <span className="font-semibold">
            {entry.dataKey === 'vh' ? `${entry.value} dB` : entry.value.toFixed(2)}
          </span>
        </p>
      ))}
    </div>
  );
}

export default function YieldChart({
  data = DEFAULT_SERIES,
  stages = DEFAULT_STAGES,
  title = 'NDVI & SAR VH Backscatter Trajectory',
  subtitle = 'Sentinel-2 Optical NDVI and Sentinel-1 SAR VH (dB) across crop growth stages — Sehore District',
  height = 320,
}) {
  return (
    <div className="stat-card">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-4">
        <div>
          <h3 className="text-base font-semibold text-gray-800">{title}</h3>
          <p className="text-xs text-gray-500 mt-0.5">{subtitle}</p>
        </div>
        <div className="flex items-center gap-3 text-xs text-gray-500">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-kharif-600" />
            NDVI (0–1)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-wheat-600" />
            SAR VH (dB)
          </span>
        </div>
      </div>

      <div style={{ width: '100%', height }}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 22, right: 16, left: 0, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
            <XAxis
              dataKey="date"
              tick={{ fontSize: 11, fill: '#6b7280' }}
              axisLine={{ stroke: '#e5e7eb' }}
              tickLine={false}
            />
            <YAxis
              yAxisId="ndvi"
              domain={[0, 1]}
              tick={{ fontSize: 11, fill: '#15803d' }}
              axisLine={false}
              tickLine={false}
              label={{
                value: 'NDVI',
                angle: -90,
                position: 'insideLeft',
                style: { fontSize: 11, fill: '#15803d' },
              }}
            />
            <YAxis
              yAxisId="vh"
              orientation="right"
              domain={[-20, -10]}
              tick={{ fontSize: 11, fill: '#b45309' }}
              axisLine={false}
              tickLine={false}
              label={{
                value: 'VH (dB)',
                angle: 90,
                position: 'insideRight',
                style: { fontSize: 11, fill: '#b45309' },
              }}
            />
            <Tooltip content={<CustomTooltip />} />
            <Legend wrapperStyle={{ fontSize: 12 }} />

            {stages.map((st) => (
              <ReferenceLine
                key={st.date}
                x={st.date}
                yAxisId="ndvi"
                stroke="#9ca3af"
                strokeDasharray="4 4"
                label={{
                  value: st.label,
                  position: 'top',
                  fill: '#4b5563',
                  fontSize: 10,
                }}
              />
            ))}

            <Line
              yAxisId="ndvi"
              type="monotone"
              dataKey="ndvi"
              name="Sentinel-2 NDVI"
              stroke="#16a34a"
              strokeWidth={2.5}
              dot={{ r: 3.5, fill: '#16a34a' }}
              activeDot={{ r: 5 }}
            />
            <Line
              yAxisId="vh"
              type="monotone"
              dataKey="vh"
              name="Sentinel-1 VH (dB)"
              stroke="#d97706"
              strokeWidth={2}
              strokeDasharray="5 3"
              dot={{ r: 3, fill: '#d97706' }}
              activeDot={{ r: 5 }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
