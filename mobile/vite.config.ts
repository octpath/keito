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

export default defineConfig({
  plugins: [keitoPresetsPlugin()],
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
});
