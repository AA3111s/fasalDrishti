import React, { useMemo, useState } from 'react';

const LOSS_EVENTS = [
  {
    id: 'EVT-101',
    date: '2023-08-22',
    village: 'Bilkisganj',
    block: 'Sehore',
    type: 'waterlogging',
    typeLabel: 'Waterlogging',
    areaHa: 420,
    estLossPct: 28,
    severity: 'High',
    source: 'Sentinel-1 SAR',
  },
  {
    id: 'EVT-102',
    date: '2023-09-12',
    village: 'Kothri',
    block: 'Ichhawar',
    type: 'drought',
    typeLabel: 'Drought',
    areaHa: 540,
    estLossPct: 34,
    severity: 'High',
    source: 'Sentinel-2 NDVI',
  },
  {
    id: 'EVT-103',
    date: '2023-09-04',
    village: 'Jawar',
    block: 'Ashta',
    type: 'pest',
    typeLabel: 'Pest',
    areaHa: 315,
    estLossPct: 19,
    severity: 'Medium',
    source: 'PMFBY + NDVI',
  },
  {
    id: 'EVT-104',
    date: '2023-08-18',
    village: 'Rehti',
    block: 'Budni',
    type: 'waterlogging',
    typeLabel: 'Waterlogging',
    areaHa: 265,
    estLossPct: 22,
    severity: 'Medium',
    source: 'Sentinel-1 SAR',
  },
  {
    id: 'EVT-105',
    date: '2023-09-15',
    village: 'Ichhawar Khas',
    block: 'Ichhawar',
    type: 'drought',
    typeLabel: 'Drought',
    areaHa: 380,
    estLossPct: 26,
    severity: 'High',
    source: 'Sentinel-2 NDVI',
  },
  {
    id: 'EVT-106',
    date: '2023-08-29',
    village: 'Doraha',
    block: 'Sehore',
    type: 'waterlogging',
    typeLabel: 'Waterlogging',
    areaHa: 295,
    estLossPct: 24,
    severity: 'Medium',
    source: 'Sentinel-1 SAR',
  },
  {
    id: 'EVT-107',
    date: '2023-09-08',
    village: 'Ladkui',
    block: 'Nasrullaganj',
    type: 'pest',
    typeLabel: 'Pest',
    areaHa: 210,
    estLossPct: 15,
    severity: 'Low',
    source: 'PMFBY Field',
  },
  {
    id: 'EVT-108',
    date: '2023-09-19',
    village: 'Maina',
    block: 'Ashta',
    type: 'drought',
    typeLabel: 'Drought',
    areaHa: 190,
    estLossPct: 17,
    severity: 'Medium',
    source: 'Sentinel-2 NDVI',
  },
  {
    id: 'EVT-109',
    date: '2023-08-25',
    village: 'Shahganj',
    block: 'Budni',
    type: 'waterlogging',
    typeLabel: 'Waterlogging',
    areaHa: 475,
    estLossPct: 31,
    severity: 'High',
    source: 'Sentinel-1 SAR',
  },
  {
    id: 'EVT-110',
    date: '2023-09-11',
    village: 'Gopalpur',
    block: 'Nasrullaganj',
    type: 'pest',
    typeLabel: 'Pest',
    areaHa: 160,
    estLossPct: 14,
    severity: 'Low',
    source: 'PMFBY + NDVI',
  },
];

const BLOCKS = ['All', 'Sehore', 'Ashta', 'Ichhawar', 'Nasrullaganj', 'Budni'];
const TYPES = [
  { value: 'All', label: 'All Types' },
  { value: 'drought', label: 'Drought' },
  { value: 'waterlogging', label: 'Waterlogging' },
  { value: 'pest', label: 'Pest' },
];

export default function LossEvents() {
  const [selectedBlock, setSelectedBlock] = useState('All');
  const [selectedType, setSelectedType] = useState('All');

  const filteredEvents = useMemo(() => {
    return LOSS_EVENTS.filter((ev) => {
      const matchBlock = selectedBlock === 'All' || ev.block === selectedBlock;
      const matchType = selectedType === 'All' || ev.type === selectedType;
      return matchBlock && matchType;
    });
  }, [selectedBlock, selectedType]);

  const stats = useMemo(() => {
    const totalArea = filteredEvents.reduce((sum, ev) => sum + ev.areaHa, 0);
    const highSeverity = filteredEvents.filter((ev) => ev.severity === 'High').length;
    const avgLossPct = filteredEvents.length
      ? (
          filteredEvents.reduce((sum, ev) => sum + ev.estLossPct, 0) /
          filteredEvents.length
        ).toFixed(1)
      : '0.0';

    return {
      count: filteredEvents.length,
      totalArea,
      highSeverity,
      avgLossPct,
    };
  }, [filteredEvents]);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-kharif-800">Crop Loss Events</h1>
          <p className="text-sm text-gray-500 mt-0.5">
            Satellite-detected &amp; PMFBY-verified crop stress events across Sehore District
          </p>
        </div>
      </div>

      {/* Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="stat-card">
          <p className="text-xs font-medium uppercase tracking-wider text-gray-400">
            Filtered Events
          </p>
          <p className="text-2xl font-bold text-gray-800 mt-2">{stats.count}</p>
          <p className="text-xs text-gray-500 mt-1">Out of {LOSS_EVENTS.length} recorded events</p>
        </div>

        <div className="stat-card">
          <p className="text-xs font-medium uppercase tracking-wider text-gray-400">
            Affected Area
          </p>
          <p className="text-2xl font-bold text-kharif-800 mt-2">
            {stats.totalArea.toLocaleString('en-IN')} ha
          </p>
          <p className="text-xs text-gray-500 mt-1">Estimated impacted cropland</p>
        </div>

        <div className="stat-card">
          <p className="text-xs font-medium uppercase tracking-wider text-gray-400">
            High-Severity Alerts
          </p>
          <p className="text-2xl font-bold text-drought mt-2">{stats.highSeverity}</p>
          <p className="text-xs text-gray-500 mt-1">Requires immediate CCE verification</p>
        </div>

        <div className="stat-card">
          <p className="text-xs font-medium uppercase tracking-wider text-gray-400">
            Mean Yield Impact
          </p>
          <p className="text-2xl font-bold text-wheat-700 mt-2">-{stats.avgLossPct}%</p>
          <p className="text-xs text-gray-500 mt-1">Average estimated yield reduction</p>
        </div>
      </div>

      {/* Filters & Table */}
      <div className="stat-card overflow-hidden p-0">
        <div className="px-5 py-4 border-b border-gray-100 flex flex-col md:flex-row md:items-center md:justify-between gap-3">
          <h2 className="text-base font-semibold text-gray-800">
            Event Log
          </h2>

          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-2">
              <label htmlFor="block-filter" className="text-xs font-medium text-gray-500">
                Block:
              </label>
              <select
                id="block-filter"
                value={selectedBlock}
                onChange={(e) => setSelectedBlock(e.target.value)}
                className="bg-white border border-gray-200 rounded-lg px-3 py-1.5 text-sm text-gray-700 focus:outline-none focus:ring-2 focus:ring-kharif-500"
              >
                {BLOCKS.map((b) => (
                  <option key={b} value={b}>
                    {b === 'All' ? 'All Blocks' : b}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex items-center gap-2">
              <label htmlFor="type-filter" className="text-xs font-medium text-gray-500">
                Type:
              </label>
              <select
                id="type-filter"
                value={selectedType}
                onChange={(e) => setSelectedType(e.target.value)}
                className="bg-white border border-gray-200 rounded-lg px-3 py-1.5 text-sm text-gray-700 focus:outline-none focus:ring-2 focus:ring-kharif-500"
              >
                {TYPES.map((t) => (
                  <option key={t.value} value={t.value}>
                    {t.label}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-gray-100 text-sm">
            <thead className="bg-gray-50 text-xs uppercase tracking-wider text-gray-500">
              <tr>
                <th className="px-5 py-3 text-left font-semibold">Event ID</th>
                <th className="px-5 py-3 text-left font-semibold">Date</th>
                <th className="px-5 py-3 text-left font-semibold">Village</th>
                <th className="px-5 py-3 text-left font-semibold">Block</th>
                <th className="px-5 py-3 text-left font-semibold">Loss Type</th>
                <th className="px-5 py-3 text-right font-semibold">Affected Area</th>
                <th className="px-5 py-3 text-right font-semibold">Est. Loss</th>
                <th className="px-5 py-3 text-left font-semibold">Severity</th>
                <th className="px-5 py-3 text-left font-semibold">Detection Source</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-100 bg-white">
              {filteredEvents.length === 0 ? (
                <tr>
                  <td colSpan={9} className="px-5 py-8 text-center text-gray-400">
                    No loss events match the selected filters.
                  </td>
                </tr>
              ) : (
                filteredEvents.map((ev) => (
                  <tr key={ev.id} className="hover:bg-kharif-50/40 transition-colors">
                    <td className="px-5 py-3.5 font-mono text-xs text-gray-500">{ev.id}</td>
                    <td className="px-5 py-3.5 text-gray-600">{ev.date}</td>
                    <td className="px-5 py-3.5 font-semibold text-gray-800">{ev.village}</td>
                    <td className="px-5 py-3.5 text-gray-600">{ev.block}</td>
                    <td className="px-5 py-3.5">
                      <span className={`badge badge-${ev.type}`}>{ev.typeLabel}</span>
                    </td>
                    <td className="px-5 py-3.5 text-right text-gray-700">
                      {ev.areaHa.toLocaleString('en-IN')} ha
                    </td>
                    <td className="px-5 py-3.5 text-right font-medium text-drought">
                      -{ev.estLossPct}%
                    </td>
                    <td className="px-5 py-3.5">
                      <span
                        className={`text-xs font-semibold ${
                          ev.severity === 'High'
                            ? 'text-drought'
                            : ev.severity === 'Medium'
                            ? 'text-wheat-700'
                            : 'text-gray-600'
                        }`}
                      >
                        {ev.severity}
                      </span>
                    </td>
                    <td className="px-5 py-3.5 text-xs text-gray-500">{ev.source}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
