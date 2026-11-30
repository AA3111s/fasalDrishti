import React, { useEffect, useRef, useState } from 'react';
import maplibregl from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';

const SEHORE_VILLAGES_GEOJSON = {
  type: 'FeatureCollection',
  features: [
    {
      type: 'Feature',
      properties: {
        id: 'V01',
        village: 'Bilkisganj',
        block: 'Sehore',
        crop: 'Soybean',
        yield_q_ha: 16.8,
        ndvi: 0.76,
        area_ha: 1420,
        status: 'Healthy',
      },
      geometry: {
        type: 'Polygon',
        coordinates: [[
          [77.01, 23.16], [77.08, 23.16], [77.09, 23.21], [77.02, 23.22], [77.01, 23.16],
        ]],
      },
    },
    {
      type: 'Feature',
      properties: {
        id: 'V02',
        village: 'Shyampur',
        block: 'Sehore',
        crop: 'Soybean',
        yield_q_ha: 18.4,
        ndvi: 0.81,
        area_ha: 1680,
        status: 'High Yield',
      },
      geometry: {
        type: 'Polygon',
        coordinates: [[
          [77.05, 23.28], [77.13, 23.28], [77.14, 23.34], [77.06, 23.34], [77.05, 23.28],
        ]],
      },
    },
    {
      type: 'Feature',
      properties: {
        id: 'V03',
        village: 'Doraha',
        block: 'Sehore',
        crop: 'Soybean',
        yield_q_ha: 13.4,
        ndvi: 0.64,
        area_ha: 1290,
        status: 'Waterlogging Alert',
      },
      geometry: {
        type: 'Polygon',
        coordinates: [[
          [77.15, 23.24], [77.22, 23.24], [77.23, 23.30], [77.15, 23.30], [77.15, 23.24],
        ]],
      },
    },
    {
      type: 'Feature',
      properties: {
        id: 'V04',
        village: 'Ashta',
        block: 'Ashta',
        crop: 'Soybean',
        yield_q_ha: 19.1,
        ndvi: 0.83,
        area_ha: 1950,
        status: 'High Yield',
      },
      geometry: {
        type: 'Polygon',
        coordinates: [[
          [76.71, 23.00], [76.79, 23.00], [76.80, 23.06], [76.72, 23.07], [76.71, 23.00],
        ]],
      },
    },
    {
      type: 'Feature',
      properties: {
        id: 'V05',
        village: 'Jawar',
        block: 'Ashta',
        crop: 'Soybean',
        yield_q_ha: 15.2,
        ndvi: 0.72,
        area_ha: 1540,
        status: 'Pest Watch',
      },
      geometry: {
        type: 'Polygon',
        coordinates: [[
          [76.62, 22.95], [76.70, 22.95], [76.70, 23.01], [76.63, 23.02], [76.62, 22.95],
        ]],
      },
    },
    {
      type: 'Feature',
      properties: {
        id: 'V06',
        village: 'Maina',
        block: 'Ashta',
        crop: 'Soybean',
        yield_q_ha: 17.6,
        ndvi: 0.79,
        area_ha: 1380,
        status: 'Healthy',
      },
      geometry: {
        type: 'Polygon',
        coordinates: [[
          [76.81, 23.03], [76.89, 23.03], [76.89, 23.09], [76.82, 23.09], [76.81, 23.03],
        ]],
      },
    },
    {
      type: 'Feature',
      properties: {
        id: 'V07',
        village: 'Ichhawar',
        block: 'Ichhawar',
        crop: 'Soybean',
        yield_q_ha: 11.8,
        ndvi: 0.59,
        area_ha: 1610,
        status: 'Moisture Stress',
      },
      geometry: {
        type: 'Polygon',
        coordinates: [[
          [76.98, 22.99], [77.06, 22.99], [77.07, 23.05], [76.99, 23.05], [76.98, 22.99],
        ]],
      },
    },
    {
      type: 'Feature',
      properties: {
        id: 'V08',
        village: 'Kothri',
        block: 'Ichhawar',
        crop: 'Soybean',
        yield_q_ha: 9.6,
        ndvi: 0.52,
        area_ha: 1180,
        status: 'Drought Stress',
      },
      geometry: {
        type: 'Polygon',
        coordinates: [[
          [76.89, 23.06], [76.97, 23.06], [76.97, 23.12], [76.90, 23.12], [76.89, 23.06],
        ]],
      },
    },
    {
      type: 'Feature',
      properties: {
        id: 'V09',
        village: 'Ladkui',
        block: 'Nasrullaganj',
        crop: 'Soybean',
        yield_q_ha: 15.9,
        ndvi: 0.74,
        area_ha: 1740,
        status: 'Healthy',
      },
      geometry: {
        type: 'Polygon',
        coordinates: [[
          [77.22, 22.74], [77.31, 22.74], [77.32, 22.80], [77.23, 22.80], [77.22, 22.74],
        ]],
      },
    },
    {
      type: 'Feature',
      properties: {
        id: 'V10',
        village: 'Rehti',
        block: 'Budni',
        crop: 'Soybean',
        yield_q_ha: 14.3,
        ndvi: 0.69,
        area_ha: 1510,
        status: 'Moderate',
      },
      geometry: {
        type: 'Polygon',
        coordinates: [[
          [77.41, 22.73], [77.49, 22.73], [77.50, 22.79], [77.42, 22.79], [77.41, 22.73],
        ]],
      },
    },
    {
      type: 'Feature',
      properties: {
        id: 'V11',
        village: 'Shahganj',
        block: 'Budni',
        crop: 'Soybean',
        yield_q_ha: 12.7,
        ndvi: 0.62,
        area_ha: 1340,
        status: 'Waterlogging Alert',
      },
      geometry: {
        type: 'Polygon',
        coordinates: [[
          [77.55, 22.82], [77.63, 22.82], [77.64, 22.88], [77.56, 22.88], [77.55, 22.82],
        ]],
      },
    },
  ],
};

const YIELD_LEGEND = [
  { label: '> 18 q/ha (Very High)', color: '#15803d' },
  { label: '15 – 18 q/ha (Good)', color: '#22c55e' },
  { label: '12 – 15 q/ha (Moderate)', color: '#f59e0b' },
  { label: '< 12 q/ha (Low / Stress)', color: '#dc2626' },
];

export default function MapView() {
  const mapContainerRef = useRef(null);
  const mapRef = useRef(null);
  const [selectedVillage, setSelectedVillage] = useState(null);

  useEffect(() => {
    if (!mapContainerRef.current || mapRef.current) return;

    const map = new maplibregl.Map({
      container: mapContainerRef.current,
      style: {
        version: 8,
        sources: {
          osm: {
            type: 'raster',
            tiles: ['https://tile.openstreetmap.org/{z}/{x}/{y}.png'],
            tileSize: 256,
            attribution: '&copy; OpenStreetMap contributors',
          },
        },
        layers: [
          {
            id: 'osm-tiles',
            type: 'raster',
            source: 'osm',
            minzoom: 0,
            maxzoom: 19,
          },
        ],
      },
      center: [77.1, 23.2],
      zoom: 9.4,
    });

    map.addControl(new maplibregl.NavigationControl(), 'top-right');

    map.on('load', () => {
      map.addSource('sehore-villages', {
        type: 'geojson',
        data: SEHORE_VILLAGES_GEOJSON,
      });

      map.addLayer({
        id: 'villages-fill',
        type: 'fill',
        source: 'sehore-villages',
        paint: {
          'fill-color': [
            'step',
            ['get', 'yield_q_ha'],
            '#dc2626',
            12,
            '#f59e0b',
            15,
            '#22c55e',
            18,
            '#15803d',
          ],
          'fill-opacity': 0.72,
        },
      });

      map.addLayer({
        id: 'villages-outline',
        type: 'line',
        source: 'sehore-villages',
        paint: {
          'line-color': '#14532d',
          'line-width': 1.5,
        },
      });

      map.on('mouseenter', 'villages-fill', () => {
        map.getCanvas().style.cursor = 'pointer';
      });

      map.on('mouseleave', 'villages-fill', () => {
        map.getCanvas().style.cursor = '';
      });

      map.on('click', 'villages-fill', (e) => {
        const feature = e.features?.[0];
        if (!feature) return;

        const props = feature.properties;
        setSelectedVillage(props);

        const html = `
          <div class="space-y-1 min-w-[180px]">
            <p class="font-bold text-kharif-800 text-sm">${props.village}</p>
            <p class="text-xs text-gray-500">${props.block} Block • ${props.crop}</p>
            <div class="pt-1 border-t border-gray-100 text-xs space-y-0.5">
              <p><span class="text-gray-500">Predicted Yield:</span> <strong>${props.yield_q_ha} q/ha</strong></p>
              <p><span class="text-gray-500">Peak NDVI:</span> <strong>${props.ndvi}</strong></p>
              <p><span class="text-gray-500">Area:</span> <strong>${Number(props.area_ha).toLocaleString('en-IN')} ha</strong></p>
              <p><span class="text-gray-500">Status:</span> <strong>${props.status}</strong></p>
            </div>
          </div>
        `;

        new maplibregl.Popup({ offset: 12 })
          .setLngLat(e.lngLat)
          .setHTML(html)
          .addTo(map);
      });
    });

    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  return (
    <div className="space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
        <div>
          <h1 className="text-2xl font-bold text-kharif-800">
            Sehore Village Yield Map
          </h1>
          <p className="text-sm text-gray-500">
            Centered on Sehore (23.2°N, 77.1°E) — click any village polygon to inspect yield &amp; NDVI
          </p>
        </div>
        {selectedVillage && (
          <div className="bg-kharif-50 border border-kharif-200 rounded-lg px-3 py-1.5 text-xs text-kharif-800">
            Selected: <strong>{selectedVillage.village}</strong> ({selectedVillage.yield_q_ha} q/ha)
          </div>
        )}
      </div>

      <div className="relative rounded-xl overflow-hidden border border-gray-200 shadow-sm bg-gray-100">
        <div ref={mapContainerRef} className="w-full h-[540px]" />

        {/* Yield Legend */}
        <div className="absolute bottom-4 left-4 bg-white/95 backdrop-blur-sm rounded-lg shadow-md border border-gray-200 p-3 z-10">
          <p className="text-xs font-semibold text-gray-800 mb-2">
            Predicted Yield (q/ha)
          </p>
          <div className="space-y-1.5">
            {YIELD_LEGEND.map((item) => (
              <div key={item.label} className="flex items-center gap-2 text-xs text-gray-700">
                <span
                  className="w-3.5 h-3.5 rounded-sm inline-block shrink-0"
                  style={{ backgroundColor: item.color }}
                />
                <span>{item.label}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
