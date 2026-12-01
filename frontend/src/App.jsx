import React from 'react';
import { Routes, Route } from 'react-router-dom';
import Layout from './components/Layout';
import Dashboard from './components/Dashboard';
import Checkpoint from './components/Checkpoint';
import MapView from './components/MapView';
import BlockComparison from './components/BlockComparison';
import LossEvents from './components/LossEvents';

function About() {
  return (
    <div className="max-w-3xl mx-auto space-y-6">
      <h1 className="text-3xl font-bold text-kharif-800">About FasalDrishti</h1>
      <p className="text-lg text-gray-600 leading-relaxed">
        <strong>FasalDrishti (फसलदृष्टि)</strong> is a satellite-based crop monitoring
        system built for the Sehore district of Madhya Pradesh. It fuses Sentinel-2
        optical imagery, Sentinel-1 SAR data, and ground-truth PMFBY records to
        provide near-real-time yield estimation and crop-loss detection.
      </p>
      <div className="grid md:grid-cols-2 gap-4 pt-2">
        {[
          { label: 'District', value: 'Sehore, Madhya Pradesh' },
          { label: 'Key Crops', value: 'Soybean (Kharif), Wheat (Rabi)' },
          { label: 'Data Sources', value: 'Sentinel-1, Sentinel-2, PMFBY' },
          { label: 'Resolution', value: '10 m (Sentinel-2)' },
          { label: 'Temporal Coverage', value: '2019 – 2024' },
          { label: 'Models', value: 'XGBoost, Random Forest, LSTM' },
        ].map(({ label, value }) => (
          <div key={label} className="stat-card">
            <p className="text-xs uppercase tracking-wider text-gray-400 mb-1">{label}</p>
            <p className="text-sm font-medium text-gray-800">{value}</p>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function App() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<Dashboard />} />
        <Route path="/checkpoint" element={<Checkpoint />} />
        <Route path="/map" element={<MapView />} />
        <Route path="/blocks" element={<BlockComparison />} />
        <Route path="/loss" element={<LossEvents />} />
        <Route path="/about" element={<About />} />
      </Routes>
    </Layout>
  );
}
