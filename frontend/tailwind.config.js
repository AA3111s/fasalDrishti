/** @type {import('tailwindcss').Config} */
export default {
  content: [
    './index.html',
    './src/**/*.{js,ts,jsx,tsx}',
  ],
  theme: {
    extend: {
      colors: {
        // Primary greens — healthy crop palette
        kharif: {
          50:  '#f0fdf4',
          100: '#dcfce7',
          200: '#bbf7d0',
          300: '#86efac',
          400: '#4ade80',
          500: '#22c55e',
          600: '#16a34a',
          700: '#15803d',
          800: '#166534',
          900: '#14532d',
        },
        // Earth tones — soil & terrain
        earth: {
          50:  '#fdf8f0',
          100: '#f5e6d3',
          200: '#e8cba7',
          300: '#d4a76a',
          400: '#c08b3f',
          500: '#a67328',
          600: '#8b5e1f',
          700: '#6f4a18',
          800: '#573a13',
          900: '#3d2a0e',
        },
        // Wheat gold
        wheat: {
          50:  '#fffbeb',
          100: '#fef3c7',
          200: '#fde68a',
          300: '#fcd34d',
          400: '#fbbf24',
          500: '#f59e0b',
          600: '#d97706',
          700: '#b45309',
          800: '#92400e',
          900: '#78350f',
        },
        // Alert / loss colours
        drought:      '#dc2626',
        waterlogging: '#2563eb',
        pest:         '#ea580c',
      },
      fontFamily: {
        sans: ['Inter', 'Noto Sans Devanagari', 'system-ui', 'sans-serif'],
      },
    },
  },
  plugins: [],
};
