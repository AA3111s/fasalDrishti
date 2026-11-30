import React, { useState } from 'react';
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

const BLOCK_DATA_BY_YEAR = {
  '2023': [
    {
      block: 'Sehore',
      villages: 248,
      areaHa: 64200,
      meanNdvi: 0.77,
      predictedYield: 16.9,
      pmfbyYield: 16.4,
      yoyChange: '+8.3%',
      lossAreaHa: 920,
      stress: 'Waterlogging',
    },
    {
      block: 'Ashta',
      villages: 294,
      areaHa: 78500,
      meanNdvi: 0.80,
      predictedYield: 17.4,
      pmfbyYield: 17.1,
      yoyChange: '+8.1%',
      lossAreaHa: 710,
      stress: 'Pest',
    },
    {
      block: 'Ichhawar',
      villages: 176,
      areaHa: 48900,
      meanNdvi: 0.68,
      predictedYield: 14.2,
      pmfbyYield: 13.9,
      yoyChange: '+6.0%',
      lossAreaHa: 1180,
      stress: 'Drought',
    },
    {
      block: 'Nasrullaganj',
      villages: 169,
      areaHa: 51300,
      meanNdvi: 0.74,
      predictedYield: 15.6,
      pmfbyYield: 15.3,
      yoyChange: '+6.1%',
      lossAreaHa: 640,
      stress: 'Minimal',
    },
    {
      block: 'Budni',
      villages: 144,
      areaHa: 41600,
      meanNdvi: 0.71,
      predictedYield: 14.9,
      pmfbyYield: 14.5,
      yoyChange: '+5.7%',
      lossAreaHa: 760,
      stress: 'Waterlogging',
    },
  ],
  '2022': [
    {
      block: 'Sehore',
      villages: 248,
      areaHa: 63100,
      meanNdvi: 0.73,
      predictedYield: 15.6,
      pmfbyYield: 15.2,
      yoyChange: '-2.5%',
      lossAreaHa: 1450,
      stress: 'Waterlogging',
    },
    {
      block: 'Ashta',
      villages: 294,
      areaHa: 77200,
      meanNdvi: 0.75,
      predictedYield: 16.1,
      pmfbyYield: 15.8,
      yoyChange: '-3.0%',
      lossAreaHa: 1120,
      stress: 'Waterlogging',
    },
    {
      block: 'Ichhawar',
      villages: 176,
      areaHa: 48100,
      meanNdvi: 0.65,
      predictedYield: 13.4,
      pmfbyYield: 13.1,
      yoyChange: '-4.3%',
      lossAreaHa: 1390,
      stress: 'Pest',
    },
    {
      block: 'Nasrullaganj',
      villages: 169,
      areaHa: 50400,
      meanNdvi: 0.71,
      predictedYield: 14.7,
      pmfbyYield: 14.5,
      yoyChange: '-2.0%',
      lossAreaHa: 980,
      stress: 'Waterlogging',
    },
    {
      block: 'Budni',
      villages: 144,
      areaHa: 41000,
      meanNdvi: 0.69,
      predictedYield: 14.1,
      pmfbyYield: 13.8,
      yoyChange: '-4.1%',
      lossAreaHa: 1510,
      stress: 'Waterlogging',
    },
  ],
  '2021': [
    {
      block: 'Sehore',
      villages: 248,
      areaHa: 62400,
      meanNdvi: 0.75,
      predictedYield: 16.0,
      pmfbyYield: 15.7,
      yoyChange: '+3.9%',
      lossAreaHa: 840,
      stress: 'Pest',
    },
    {
      block: 'Ashta',
      villages: 294,
      areaHa: 76500,
      meanNdvi: 0.77,
      predictedYield: 16.6,
      pmfbyYield: 16.2,
      yoyChange: '+4.4%',
      lossAreaHa: 760,
      stress: 'Minimal',
    },
    {
      block: 'Ichhawar',
      villages: 176,
      areaHa: 47600,
      meanNdvi: 0.67,
      predictedYield: 14.0,
      pmfbyYield: 13.7,
      yoyChange: '+2.9%',
      lossAreaHa: 990,
      stress: 'Drought',
    },
    {
      block: 'Nasrullaganj',
      villages: 169,
      areaHa: 49800,
      meanNdvi: 0.72,
      predictedYield: 15.0,
      pmfbyYield: 14.8,
      yoyChange: '+3.4%',
      lossAreaHa: 690,
      stress: 'Minimal',
    },
    {
      block: 'Budni',
      villages: 144,
      areaHa: 40500,
      meanNdvi: 0.70,
      predictedYield: 14.7,
      pmfbyYield: 14.3,
      yoyChange: '+3.5%',
      lossAreaHa: 720,
      stress: 'Waterlogging',
    },
  ],
};

export default function BlockComparison() {
  const [year, setYear] = useState('2023');
  const rows = BLOCK_DATA_BY_YEAR[year];

  return (
    <div className="space-y-6">
      {/* Header & Year Selector */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-kharif-800">
            Block-Level Yield Comparison
          </h1>
          <p className="text-sm text-gray-500 mt-0.5">
            Comparing all 5 blocks of Sehore District (Kharif Soybean, q/ha)
          </p>
        </div>

        <div className="inline-flex rounded-lg bg-white border border-gray-200 p-1 shadow-sm">
          {['2021', '2022', '2023'].map((yr) => (
            <button
              key={yr}
              type="button"
              onClick={() => setYear(yr)}
              className={`px-4 py-1.5 rounded-md text-sm font-medium transition-colors ${
                year === yr
                  ? 'bg-kharif-600 text-white'
                  : 'text-gray-600 hover:bg-kharif-50 hover:text-kharif-700'
              }`}
            >
              {yr}
            </button>
          ))}
        </div>
      </div>

      {/* Recharts BarChart */}
      <div className="stat-card">
        <div className="mb-4">
          <h2 className="text-base font-semibold text-gray-800">
            Predicted vs. PMFBY Ground-Truth Yield ({year})
          </h2>
          <p className="text-xs text-gray-500">
            Yield in quintals per hectare (q/ha) across Sehore&apos;s 5 development blocks
          </p>
        </div>

        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={rows} margin={{ top: 10, right: 16, left: -8, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
              <XAxis dataKey="block" tick={{ fontSize: 12, fill: '#374151' }} axisLine={false} tickLine={false} />
              <YAxis tick={{ fontSize: 12, fill: '#6b7280' }} axisLine={false} tickLine={false} unit=" q" />
              <Tooltip
                contentStyle={{ borderRadius: '0.5rem', borderColor: '#e5e7eb', fontSize: '12px' }}
                formatter={(value) => [`${value} q/ha`]}
              />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Bar dataKey="predictedYield" name="Model Predicted (q/ha)" fill="#16a34a" radius={[4, 4, 0, 0]} />
              <Bar dataKey="pmfbyYield" name="PMFBY CCE Actual (q/ha)" fill="#f59e0b" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Block-level Stats Table */}
      <div className="stat-card overflow-hidden p-0">
        <div className="px-5 py-4 border-b border-gray-100">
          <h2 className="text-base font-semibold text-gray-800">
            Block-Level Statistics ({year})
          </h2>
        </div>
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-gray-100 text-sm">
            <thead className="bg-gray-50 text-xs uppercase tracking-wider text-gray-500">
              <tr>
                <th className="px-5 py-3 text-left font-semibold">Block</th>
                <th className="px-5 py-3 text-right font-semibold">Villages</th>
                <th className="px-5 py-3 text-right font-semibold">Cropped Area</th>
                <th className="px-5 py-3 text-right font-semibold">Mean NDVI</th>
                <th className="px-5 py-3 text-right font-semibold">Predicted Yield</th>
                <th className="px-5 py-3 text-right font-semibold">PMFBY Yield</th>
                <th className="px-5 py-3 text-right font-semibold">YoY Change</th>
                <th className="px-5 py-3 text-right font-semibold">Loss Area</th>
                <th className="px-5 py-3 text-left font-semibold">Dominant Stress</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-100 bg-white">
              {rows.map((row) => (
                <tr key={row.block} className="hover:bg-kharif-50/40 transition-colors">
                  <td className="px-5 py-3.5 font-semibold text-gray-800">{row.block}</td>
                  <td className="px-5 py-3.5 text-right text-gray-600">{row.villages}</td>
                  <td className="px-5 py-3.5 text-right text-gray-600">
                    {row.areaHa.toLocaleString('en-IN')} ha
                  </td>
                  <td className="px-5 py-3.5 text-right font-medium text-kharif-700">
                    {row.meanNdvi.toFixed(2)}
                  </td>
                  <td className="px-5 py-3.5 text-right font-semibold text-gray-800">
                    {row.predictedYield} q/ha
                  </td>
                  <td className="px-5 py-3.5 text-right text-gray-600">
                    {row.pmfbyYield} q/ha
                  </td>
                  <td
                    className={`px-5 py-3.5 text-right font-medium ${
                      row.yoyChange.startsWith('+') ? 'text-kharif-600' : 'text-drought'
                    }`}
                  >
                    {row.yoyChange}
                  </td>
                  <td className="px-5 py-3.5 text-right text-gray-600">
                    {row.lossAreaHa.toLocaleString('en-IN')} ha
                  </td>
                  <td className="px-5 py-3.5 text-gray-700">{row.stress}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
