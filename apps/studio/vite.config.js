// SPDX-License-Identifier: GPL-3.0-or-later
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  // during development, `olb serve` answers the requests
  server: { proxy: { "/api": { target: "http://127.0.0.1:8800", ws: true } } },
});
