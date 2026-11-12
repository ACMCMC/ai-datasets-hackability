import fs from "fs"
import path from "path"
import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig, type Plugin } from "vite"

// Parts B and C live in local/data and are only served by the "full" mode (npm run dev:full, npm run build:full).
const local = (): Plugin => ({
  name: "local-data",
  configureServer(server) {
    server.middlewares.use("/data", (req, res, next) => {
      const f = path.join(__dirname, "local/data", (req.url ?? "").split("?")[0])
      if (!fs.existsSync(f) || !fs.statSync(f).isFile()) return next()
      res.setHeader("Content-Type", "application/gzip")
      fs.createReadStream(f).pipe(res)
    })
  },
  closeBundle() {
    const out = path.join(__dirname, process.env.OUT_DIR ?? "dist-full", "data")
    fs.mkdirSync(out, { recursive: true })
    for (const f of fs.readdirSync(path.join(__dirname, "local/data"))) fs.copyFileSync(path.join(__dirname, "local/data", f), path.join(out, f))
  },
})

export default defineConfig(({ mode }) => ({
  plugins: [react(), tailwindcss(), ...(mode === "full" ? [local()] : [])],
  // polling instead of inotify: this machine's watcher limit is used up, and without watchers the dev server keeps serving the public files it saw at startup (a regenerated data folder then answers with the page's HTML)
  server: { watch: { usePolling: true, interval: 1500 } },
  build: { outDir: mode === "full" ? "dist-full" : "dist" },
  resolve: { alias: { "@": path.resolve(__dirname, "./src") } },
}))
