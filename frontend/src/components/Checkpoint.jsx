import React, { useEffect, useRef, useState } from 'react';
import maplibregl from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import YieldChart from './YieldChart';

function ParcelMap({ parcels }) {
  const container = useRef(null);

  useEffect(() => {
    const points = {
      type: 'FeatureCollection',
      features: parcels.map((parcel) => ({
        type: 'Feature',
        geometry: { type: 'Point', coordinates: [parcel.lon, parcel.lat] },
        properties: parcel,
      })),
    };
    let map;
    try {
      map = new maplibregl.Map({
        container: container.current,
        center: [77.08, 23.2],
        zoom: 9,
        style: {
          version: 8,
          sources: {
            osm: {
              type: 'raster',
              tiles: ['https://tile.openstreetmap.org/{z}/{x}/{y}.png'],
              tileSize: 256,
              attribution: '© OpenStreetMap contributors',
            },
            parcels: { type: 'geojson', data: points },
          },
          layers: [
            { id: 'basemap', type: 'raster', source: 'osm' },
            {
              id: 'parcels',
              type: 'circle',
              source: 'parcels',
              paint: {
                'circle-radius': 5,
                'circle-color': ['case', ['get', 'flagged'], '#b45309', '#15803d'],
                'circle-stroke-width': 1,
                'circle-stroke-color': '#fff',
              },
            },
          ],
        },
      });
    } catch {
      container.current.textContent = 'The map requires WebGL.';
      return;
    }
    map.addControl(new maplibregl.NavigationControl(), 'top-right');
    map.on('click', 'parcels', ({ features, lngLat }) => {
      const { parcel_id, block, predicted } = features[0].properties;
      new maplibregl.Popup().setLngLat(lngLat)
        .setText(`${parcel_id} · ${block} · ${Number(predicted).toFixed(2)} t/ha predicted`)
        .addTo(map);
    });
    return () => map.remove();
  }, [parcels]);

  return <div className="h-80 rounded-lg overflow-hidden bg-gray-100" ref={container} aria-label="Synthetic parcel map" />;
}

export default function Checkpoint() {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');

  useEffect(() => {
    const request = new AbortController();
    async function load() {
      try {
        const response = await fetch('/api/checkpoint', { signal: request.signal });
        if (!response.ok) {
          const body = await response.json().catch(() => ({}));
          throw new Error(body.detail || `Checkpoint API returned ${response.status}.`);
        }
        setData(await response.json());
      } catch (err) {
        if (err.name !== 'AbortError') setError(err.message);
      }
    }
    load();
    return () => request.abort();
  }, []);

  if (error) return <p role="alert" className="stat-card text-red-700">{error}</p>;
  if (!data) return <p role="status">Loading checkpoint results…</p>;

  const flagged = data.parcels.filter((parcel) => parcel.flagged)
    .sort((a, b) => a.peak_ndvi - b.peak_ndvi);

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-bold text-kharif-800">Sehore Soybean Checkpoint</h1>
        <p className="text-sm text-gray-600">
          Synthetic Kharif {data.year} holdout · {data.train_count} training parcels · {data.test_count} test parcels
        </p>
      </header>
      <div className="grid gap-4 sm:grid-cols-3">
        {[
          ['RMSE', data.metrics.rmse, ' t/ha'],
          ['MAE', data.metrics.mae, ' t/ha'],
          ['R²', data.metrics.r2, ''],
        ].map(([label, value, unit]) => (
          <div className="stat-card" key={label}>
            <p className="text-sm text-gray-600">{label}</p>
            <p className="text-xl font-bold text-kharif-800">{value.toFixed(3)}{unit}</p>
          </div>
        ))}
      </div>
      <p className="text-sm text-gray-600">
        Predicting the training-set mean gives an RMSE of {data.baseline_rmse.toFixed(3)} t/ha.
      </p>
      <div className="grid gap-6 xl:grid-cols-2">
        <section className="stat-card">
          <h2 className="font-semibold mb-3">Mean Yield by Block (t/ha)</h2>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.blocks}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="block" tick={{ fontSize: 11 }} />
                <YAxis />
                <Tooltip />
                <Legend />
                <Bar dataKey="predicted" name="XGBoost prediction" fill="#15803d" />
                <Bar dataKey="actual" name="Synthetic yield label" fill="#d4a76a" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
        <section className="stat-card">
          <h2 className="font-semibold">Holdout Parcel Map</h2>
          <p className="text-xs text-gray-600 mb-3">Simulated locations. Amber marks low-NDVI flags.</p>
          <ParcelMap parcels={data.parcels} />
        </section>
      </div>
      <YieldChart data={data.trajectory} stages={[]} subtitle="Average simulated optical NDVI and VH backscatter across holdout parcels." />
      <section className="stat-card">
        <h2 className="font-semibold">Low-NDVI Flags ({flagged.length})</h2>
        <p className="text-sm text-gray-600 mb-3">Peak NDVI below the training period’s 10th percentile for the parcel’s block.</p>
        {flagged.length === 0 ? <p>No flagged parcels.</p> : (
          <ul className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
            {flagged.map((parcel) => (
              <li className="text-sm rounded bg-amber-50 p-2" key={parcel.parcel_id}>
                {parcel.parcel_id} · {parcel.block} · NDVI {parcel.peak_ndvi.toFixed(3)}
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
