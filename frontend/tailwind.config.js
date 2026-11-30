/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', '-apple-system', 'BlinkMacSystemFont', '"Segoe UI"', 'Roboto', 'sans-serif'],
        mono: ['"JetBrains Mono"', '"Fira Code"', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      colors: {
        atlas: {
          bg: 'var(--atlas-bg)',
          sidebar: 'var(--atlas-sidebar)',
          surface: 'var(--atlas-surface)',
          surfaceHover: 'var(--atlas-surface-hover)',
          card: 'var(--atlas-card)',
          border: 'var(--atlas-border)',
          borderStrong: 'var(--atlas-border-strong)',
          text: 'var(--atlas-text)',
          muted: 'var(--atlas-muted)',
          subtle: 'var(--atlas-subtle)',
        },
        studio: {
          dark: "#0F1117",
          panel: "#1A1D24",
          border: "#2A2E39",
          accent: "#3B82F6",
          hover: "#2563EB",
          danger: "#EF4444",
          success: "#10B981",
        }
      }
    },
  },
  plugins: [],
}
