import path from "path"
import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig } from "vite"

export default defineConfig({
  plugins: [react(), tailwindcss()],
  // polling instead of inotify: this machine's watcher limit is used up, and without watchers the dev server keeps serving the public files it saw at startup (a regenerated data folder then answers with the page's HTML)
  server: { watch: { usePolling: true, interval: 1500 } },
  resolve: { alias: { "@": path.resolve(__dirname, "./src") } },
})
