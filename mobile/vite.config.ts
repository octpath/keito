/// <reference types="vitest/config" />
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";

const MOBILE_ROOT = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(MOBILE_ROOT, "..");
const EXAMPLES_YARNS_DIR = path.join(REPO_ROOT, "examples", "yarns");
const EXAMPLES_PATCHES_DIR = path.join(REPO_ROOT, "examples", "patches");

const VIRTUAL_PRESETS_ID = "virtual:keito-presets";
const RESOLVED_VIRTUAL_PRESETS_ID = "\0" + VIRTUAL_PRESETS_ID;

function readTextFiles(dir: string, exts: readonly string[]): Array<{ id: string; filename: string; content: string }> {
  if (!fs.existsSync(dir)) return [];
  return fs
    .readdirSync(dir)
    .filter((f) => exts.some((ext) => f.toLowerCase().endsWith(ext)))
    .sort()
    .map((filename) => {
      const full = path.join(dir, filename);
      const id = path.parse(filename).name;
      const content = fs.readFileSync(full, "utf-8");
      return { id, filename, content };
    });
}

function walkFilesRelative(dir: string, baseDir = dir): string[] {
  if (!fs.existsSync(dir)) return [];
  const results: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...walkFilesRelative(full, baseDir));
    } else if (entry.isFile()) {
      const rel = path.relative(baseDir, full).split(path.sep).join("/");
      if (!rel.endsWith(".map") && rel !== "sw.js") {
        results.push(`./${rel}`);
      }
    }
  }
  return results.sort();
}

/**
 * Single-source-of-truth preset loader: bundles `../examples/yarns/*.yaml` and
 * `../examples/patches/*.csv` directly from the repository root without duplicating files.
 */
function keitoPresetsPlugin(): Plugin {
  return {
    name: "keito-presets-virtual-module",
    resolveId(id) {
      if (id === VIRTUAL_PRESETS_ID) return RESOLVED_VIRTUAL_PRESETS_ID;
      return null;
    },
    load(id) {
      if (id !== RESOLVED_VIRTUAL_PRESETS_ID) return null;
      const yarns = readTextFiles(EXAMPLES_YARNS_DIR, [".yaml", ".yml"]);
      const patches = readTextFiles(EXAMPLES_PATCHES_DIR, [".csv", ".tsv", ".txt"]);
      return [
        `export const PRESET_YARNS_RAW = ${JSON.stringify(yarns)};`,
        `export const PRESET_PATCHES_RAW = ${JSON.stringify(patches)};`,
      ].join("\n");
    },
    configureServer(server) {
      server.watcher.add([EXAMPLES_YARNS_DIR, EXAMPLES_PATCHES_DIR]);
      const invalidate = (changedFile: string) => {
        if (
          changedFile.startsWith(EXAMPLES_YARNS_DIR) ||
          changedFile.startsWith(EXAMPLES_PATCHES_DIR)
        ) {
          const mod = server.moduleGraph.getModuleById(RESOLVED_VIRTUAL_PRESETS_ID);
          if (mod) {
            server.moduleGraph.invalidateModule(mod);
            server.ws.send({ type: "full-reload" });
          }
        }
      };
      server.watcher.on("change", invalidate);
      server.watcher.on("add", invalidate);
      server.watcher.on("unlink", invalidate);
    },
  };
}

/**
 * Generates an offline-first precaching Service Worker (`dist/sw.js`) listing every built asset
 * with relative `./` URLs so the entire PWA works 100% offline in airplane mode & GitHub Pages subpaths.
 */
function keitoOfflinePwaPlugin(): Plugin {
  return {
    name: "keito-offline-pwa-sw",
    apply: "build",
    closeBundle() {
      const distDir = path.join(MOBILE_ROOT, "dist");
      if (!fs.existsSync(distDir)) return;
      const assets = ["./", ...walkFilesRelative(distDir)];
      const versionHash = crypto
        .createHash("sha256")
        .update(assets.join("\n"))
        .digest("hex")
        .slice(0, 12);
      const cacheName = `keito-mobile-${versionHash}`;

      const swSource = `// Auto-generated KEITO-Mobile Offline Precaching Service Worker
const CACHE_NAME = ${JSON.stringify(cacheName)};
const PRECACHE_URLS = ${JSON.stringify(assets, null, 2)};

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(PRECACHE_URLS)).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys
          .filter((k) => k.startsWith("keito-mobile-") && k !== CACHE_NAME)
          .map((k) => caches.delete(k))
      )
    ).then(() => self.clients.claim())
  );
});

self.addEventListener("message", (event) => {
  if (event.data && event.data.type === "SKIP_WAITING") {
    self.skipWaiting();
  }
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  event.respondWith(
    caches.match(req, { ignoreSearch: true }).then((cached) => {
      if (cached) return cached;
      return fetch(req)
        .then((res) => {
          if (res && res.status === 200 && res.type === "basic") {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));
          }
          return res;
        })
        .catch(() => {
          if (req.mode === "navigate") {
            return caches.match("./index.html");
          }
          return new Response("Offline", { status: 503 });
        });
    })
  );
});
`;
      fs.writeFileSync(path.join(distDir, "sw.js"), swSource, "utf-8");
    },
  };
}

export default defineConfig({
  base: "./",
  plugins: [keitoPresetsPlugin(), keitoOfflinePwaPlugin()],
  server: {
    host: "0.0.0.0",
    port: 5173,
    fs: {
      allow: [MOBILE_ROOT, REPO_ROOT],
    },
  },
  build: {
    target: "es2022",
    sourcemap: true,
    chunkSizeWarningLimit: 700,
    rollupOptions: {
      output: {
        manualChunks: {
          three: ["three"],
        },
      },
    },
  },
  test: {
    maxWorkers: process.env.CI ? 2 : undefined,
    testTimeout: 60_000,
    hookTimeout: 30_000,
    teardownTimeout: 30_000,
  },
});
