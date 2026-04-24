/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./src/**/*.{js,jsx,ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        mono: ["'JetBrains Mono'", "monospace"],
        sans: ["'DM Sans'", "system-ui", "sans-serif"],
      },
      colors: {
        bg: {
          primary: "#0a0e1a",
          secondary: "#0d1220",
          tertiary: "#111827",
          card: "rgba(255,255,255,0.04)",
        },
        accent: {
          cyan: "#00d4ff",
          purple: "#7c3aed",
          green: "#10b981",
          amber: "#f59e0b",
          red: "#ef4444",
        },
        border: {
          subtle: "rgba(255,255,255,0.08)",
          default: "rgba(255,255,255,0.12)",
        },
      },
      animation: {
        "pulse-slow": "pulse 2s cubic-bezier(0.4,0,0.6,1) infinite",
        "slide-in": "slideIn 0.35s ease forwards",
        "fade-in": "fadeIn 0.4s ease forwards",
      },
      keyframes: {
        slideIn: {
          "0%": { opacity: 0, transform: "translateY(8px)" },
          "100%": { opacity: 1, transform: "translateY(0)" },
        },
        fadeIn: {
          "0%": { opacity: 0 },
          "100%": { opacity: 1 },
        },
      },
    },
  },
  plugins: [],
};
