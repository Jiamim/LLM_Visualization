import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("node_modules/@xyflow/")) return "flow";
          if (
            id.includes("node_modules/three/") ||
            id.includes("node_modules/three-csg-ts/")
          )
            return "webgl-engine";
          if (
            id.includes("node_modules/react/") ||
            id.includes("node_modules/react-dom/") ||
            id.includes("node_modules/scheduler/")
          )
            return "react-vendor";
          if (id.includes("node_modules/lucide-react/")) return "icons";
        },
      },
    },
  },
  test: { include: ["src/**/*.test.ts"] },
});
