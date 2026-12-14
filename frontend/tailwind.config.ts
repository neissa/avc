import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        pacs: {
          bg: "#090d16",
          panel: "#0f1623",
          card: "#141e30",
          border: "#1f2e47",
          hover: "#1a2840",
          accent: "#38bdf8",
        },
      },
    },
  },
  plugins: [],
};

export default config;
