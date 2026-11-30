import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts';
import YieldChart from './YieldChart';

const SEASONS = {
  'Kharif 2023': {
    crop: 'Soybean',
    summary: {
      meanYield: '15.8 q/ha',
      yieldDelta: '+6.8% vs 2022',
      monitoredArea: '2,84,500 ha',
      villages: '1,031 villages',
      activeAlerts: 14,
      alertArea: '4,210 ha affected',
      peakNdvi: '0.78',
      ndviDate: 'Peak on Aug 30',
    },
    blockYields: [
      { block: 'Sehore', predicted: 16.9, baseline: 15.4 },
      { block: 'Ashta', predicted: 17.4, baseline: 16.0 },
      { block: 'Ichhawar', predicted: 14.2, baseline: 13.8 },
      { block: 'Nasrullaganj', predicted: 15.6, baseline: 14.9 },
      { block: 'Budni', predicted: 14.9, baseline: 14.2 },
    ],
    recentLosses: [
      {
        id: 'LE-2301',
        village: 'Bilkisganj',
        block: 'Sehore',
        type: 'waterlogging',
        label: 'Waterlogging',
        areaHa: 420,
        date: '2023-08-22',
        severity: 'High',
      },
      {
        id: 'LE-2302',
        village: 'Jawar',
        block: 'Ashta',
        type: 'pest',
        label: 'Pest (Girdle Beetle)',
        areaHa: 315,
        date: '2023-09-04',
        severity: 'Medium',
      },
      {
        id: 'LE-2303',
        village: 'Kothri',
        block: 'Ichhawar',
        type: 'drought',
        label: 'Moisture Stress',
        areaHa: 540,
        date: '2023-09-12',
        severity: 'High',
      },
      {
        id: 'LE-2304',
        village: 'Rehti',
        block: 'Budni',
        type: 'waterlogging',
        label: 'Waterlogging',
        areaHa: 265,
        date: '2023-08-18',
        severity: 'Medium',
      },
    ],
    trajectory: [
      { date: 'Jun 15', ndvi: 0.18, vh: -17.8, stage: 'Sowing' },
      { date: 'Jun 30', ndvi: 0.27, vh: -16.4 },
      { date: 'Jul 15', ndvi: 0.44, vh: -14.7, stage: 'Vegetative' },
      { date: 'Jul 30', ndvi: 0.61, vh: -13.2 },
      { date: 'Aug 15', ndvi: 0.74, vh: -11.9, stage: 'Flowering' },
      { date: 'Aug 30', ndvi: 0.78, vh: -11.4 },
      { date: 'Sep 15', ndvi: 0.69, vh: -12.1, stage: 'Pod Filling' },
      { date: 'Sep 30', ndvi: 0.51, vh: -13.8 },
      { date: 'Oct 15', ndvi: 0.31, vh: -15.9, stage: 'Harvest' },
    ],
    stages: [
      { date: 'Jun 15', label: 'Sowing' },
      { date: 'Jul 15', label: 'Vegetative' },
      { date: 'Aug 15', label: 'Flowering' },
      { date: 'Sep 15', label: 'Pod Filling' },
      { date: 'Oct 15', label: 'Harvest' },
    ],
  },
  'Rabi 2022-23': {
    crop: 'Wheat (Sharbati)',
    summary: {
      meanYield: '36.4 q/ha',
      yieldDelta: '+4.1% vs 2021-22',
      monitoredArea: '2,61,200 ha',
      villages: '1,031 villages',
      activeAlerts: 8,
      alertArea: '1,890 ha affected',
      peakNdvi: '0.82',
      ndviDate: 'Peak on Feb 10',
    },
    blockYields: [
      { block: 'Sehore', predicted: 38.2, baseline: 36.5 },
      { block: 'Ashta', predicted: 39.1, baseline: 37.2 },
      { block: 'Ichhawar', predicted: 33.8, baseline: 32.9 },
      { block: 'Nasrullaganj', predicted: 36.7, baseline: 35.4 },
      { block: 'Budni', predicted: 34.4, baseline: 33.6 },
    ],
    recentLosses: [
      {
        id: 'LE-2211',
        village: 'Shyampur',
        block: 'Sehore',
        type: 'drought',
        label: 'Terminal Heat Stress',
        areaHa: 290,
        date: '2023-03-08',
        severity: 'Medium',
      },
      {
        id: 'LE-2212',
        village: 'Maina',
        block: 'Ashta',
        type: 'pest',
        label: 'Rust / Aphid Incidence',
        areaHa: 185,
        date: '2023-02-19',
        severity: 'Low',
      },
      {
        id: 'LE-2213',
        village: 'Ladkui',
        block: 'Nasrullaganj',
        type: 'waterlogging',
        label: 'Unseasonal Hail/Rain',
        areaHa: 410,
        date: '2023-03-17',
        severity: 'High',
      },
    ],
    trajectory: [
      { date: 'Nov 15', ndvi: 0.19, vh: -17.5, stage: 'Sowing' },
      { date: 'Dec 01', ndvi: 0.34, vh: -15.8 },
      { date: 'Dec 15', ndvi: 0.52, vh: -14.1, stage: 'Tillering' },
      { date: 'Jan 15', ndvi: 0.73, vh: -12.3, stage: 'Jointing' },
      { date: 'Feb 10', ndvi: 0.82, vh: -11.2, stage: 'Heading' },
      { date: 'Mar 01', ndvi: 0.68, vh: -12.6, stage: 'Grain Filling' },
      { date: 'Mar 20', ndvi: 0.39, vh: -15.0 },
      { date: 'Apr 05', ndvi: 0.20, vh: -17.1, stage: 'Harvest' },
    ],
    stages: [
      { date: 'Nov 15', label: 'Sowing' },
      { date: 'Dec 15', label: 'Tillering' },
      { date: 'Feb 10', label: 'Heading' },
      { date: 'Mar 01', label: 'Grain Filling' },
      { date: 'Apr 05', label: 'Harvest' },
    ],
  },
  'Kharif 2022': {
    crop: 'Soybean',
    summary: {
      meanYield: '14.8 q/ha',
      yieldDelta: '-3.2% vs 2021',
      monitoredArea: '2,79,800 ha',
      villages: '1,031 villages',
      activeAlerts: 19,
      alertArea: '6,450 ha affected',
      peakNdvi: '0.73',
      ndviDate: 'Peak on Aug 25',
    },
    blockYields: [
      { block: 'Sehore', predicted: 15.6, baseline: 15.4 },
      { block: 'Ashta', predicted: 16.1, baseline: 16.0 },
      { block: 'Ichhawar', predicted: 13.4, baseline: 13.8 },
      { block: 'Nasrullaganj', predicted: 14.7, baseline: 14.9 },
      { block: 'Budni', predicted: 14.1, baseline: 14.2 },
    ],
    recentLosses: [
      {
        id: 'LE-2201',
        village: 'Doraha',
        block: 'Sehore',
        type: 'waterlogging',
        label: 'Flood / Waterlogging',
        areaHa: 680,
        date: '2022-08-24',
        severity: 'High',
      },
      {
        id: 'LE-2202',
        village: 'Shahganj',
        block: 'Budni',
        type: 'waterlogging',
        label: 'Narmada Backwater',
        areaHa: 790,
        date: '2022-08-26',
        severity: 'High',
      },
      {
        id: 'LE-2203',
        village: 'Jamonia',
        block: 'Ichhawar',
        type: 'pest',
        label: 'Yellow Mosaic Virus',
        areaHa: 340,
        date: '2022-09-09',
        severity: 'Medium',
      },
    ],
    trajectory: [
      { date: 'Jun 20', ndvi: 0.17, vh: -18.1, stage: 'Sowing' },
      { date: 'Jul 05', ndvi: 0.29, vh: -16.1 },
      { date: 'Jul 20', ndvi: 0.48, vh: -14.3, stage: 'Vegetative' },
      { date: 'Aug 10', ndvi: 0.67, vh: -12.5, stage: 'Flowering' },
      { date: 'Aug 25', ndvi: 0.73, vh: -11.6 },
      { date: 'Sep 12', ndvi: 0.61, vh: -12.9, stage: 'Pod Filling' },
      { date: 'Sep 28', ndvi: 0.44, vh: -14.5 },
      { date: 'Oct 15', ndvi: 0.24, vh: -16.8, stage: 'Harvest' },
    ],
    stages: [
      { date: 'Jun 20', label: 'Sowing' },
      { date: 'Jul 20', label: 'Vegetative' },
      { date: 'Aug 10', label: 'Flowering' },
      { date: 'Sep 12', label: 'Pod Filling' },
      { date: 'Oct 15', label: 'Harvest' },
    ],
  },
};

export default function Dashboard() {
  const [season, setSeason] = useState('Kharif 2023');
  const current = SEASONS[season];

  const cards = [
    {
      title: 'Mean Predicted Yield',
      value: current.summary.meanYield,
      sub: current.summary.yieldDelta,
      accent: 'text-kharif-700',
    },
    {
      title: 'Monitored Crop Area',
      value: current.summary.monitoredArea,
      sub: `${current.crop} • ${current.summary.villages}`,
      accent: 'text-gray-800',
    },
    {
      title: 'Active Loss Alerts',
      value: current.summary.activeAlerts,
      sub: current.summary.alertArea,
      accent: 'text-drought',
    },
    {
      title: 'District Peak NDVI',
      value: current.summary.peakNdvi,
      sub: current.summary.ndviDate,
      accent: 'text-kharif-600',
    },
  ];

  return (
    <div className="space-y-6">
      {/* Header & Season Selector */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-kharif-800">
            Sehore Crop Monitoring Overview
          </h1>
          <p className="text-sm text-gray-500 mt-0.5">
            Sentinel-1/2 fusion yield estimation &amp; anomaly tracking for {current.crop}
          </p>
        </div>

        <div className="flex items-center gap-2">
          <label htmlFor="season-select" className="text-xs font-medium text-gray-500 uppercase tracking-wider">
            Season
          </label>
          <select
            id="season-select"
            value={season}
            onChange={(e) => setSeason(e.target.value)}
            className="bg-white border border-gray-200 rounded-lg px-3 py-2 text-sm font-medium text-gray-700 shadow-sm focus:outline-none focus:ring-2 focus:ring-kharif-500"
          >
            {Object.keys(SEASONS).map((key) => (
              <option key={key} value={key}>
                {key} ({SEASONS[key].crop})
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        {cards.map((card) => (
          <div key={card.title} className="stat-card">
            <p className="text-xs font-medium uppercase tracking-wider text-gray-400">
              {card.title}
            </p>
            <p className={`text-2xl font-bold mt-2 ${card.accent}`}>{card.value}</p>
            <p className="text-xs text-gray-500 mt-1">{card.sub}</p>
          </div>
        ))}
      </div>

      {/* Main Grid: Yield by Block + Recent Loss Events */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Yield by Block BarChart */}
        <div className="stat-card lg:col-span-2">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-base font-semibold text-gray-800">
                Yield by Block ({season})
              </h2>
              <p className="text-xs text-gray-500">
                Predicted satellite yield vs. 5-year historical baseline (q/ha)
              </p>
            </div>
            <Link
              to="/blocks"
              className="text-xs font-medium text-kharif-700 hover:text-kharif-800 hover:underline"
            >
              Full comparison →
            </Link>
          </div>

          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={current.blockYields} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                <XAxis dataKey="block" tick={{ fontSize: 12, fill: '#4b5563' }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fontSize: 12, fill: '#6b7280' }} axisLine={false} tickLine={false} unit=" q" />
                <Tooltip
                  contentStyle={{ borderRadius: '0.5rem', borderColor: '#e5e7eb', fontSize: '12px' }}
                  formatter={(value) => [`${value} q/ha`]}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="predicted" name="Predicted Yield" fill="#16a34a" radius={[4, 4, 0, 0]} />
                <Bar dataKey="baseline" name="5-Yr Baseline" fill="#d4a76a" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Recent Loss Events */}
        <div className="stat-card flex flex-col">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-base font-semibold text-gray-800">Recent Loss Events</h2>
              <p className="text-xs text-gray-500">Latest satellite-flagged anomalies</p>
            </div>
            <Link
              to="/loss"
              className="text-xs font-medium text-kharif-700 hover:text-kharif-800 hover:underline"
            >
              View all →
            </Link>
          </div>

          <div className="space-y-3 flex-1">
            {current.recentLosses.map((ev) => (
              <div
                key={ev.id}
                className="p-3 rounded-lg border border-gray-100 bg-gray-50/70 hover:bg-gray-50 transition-colors"
              >
                <div className="flex items-center justify-between gap-2">
                  <p className="text-sm font-semibold text-gray-800">
                    {ev.village} <span className="font-normal text-gray-500">({ev.block})</span>
                  </p>
                  <span className={`badge badge-${ev.type}`}>{ev.label}</span>
                </div>
                <div className="flex items-center justify-between text-xs text-gray-500 mt-1.5">
                  <span>{ev.areaHa} ha affected • {ev.severity}</span>
                  <span>{ev.date}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Satellite Trajectory Chart */}
      <YieldChart
        data={current.trajectory}
        stages={current.stages}
        title={`${season} — NDVI & SAR VH Backscatter Trajectory`}
        subtitle={`District-averaged Sentinel-2 NDVI and Sentinel-1 VH backscatter for ${current.crop}`}
      />
    </div>
  );
}
