// Run the Python tests in Pyodide, under Node.js:
//
//   npm install --no-save pyodide@VERSION
//   node scripts/test_wasm.mjs [PYODIDE_DIR]
//
// PYODIDE_DIR: an unpacked Pyodide distribution, by default the npm package,
// which downloads NumPy, SciPy and pytest from the CDN.
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const dir = process.argv[2] && resolve(process.argv[2]);
const { loadPyodide } = await import(dir ? pathToFileURL(join(dir, "pyodide.mjs")) : "pyodide");
const py = await loadPyodide(dir ? { indexURL: dir } : {});
await py.loadPackage(["numpy", "scipy", "pytest"]);

const wheel = readdirSync(join(root, "dist-wasm")).find((f) => f.endsWith("wasm32.whl"));
py.unpackArchive(new Uint8Array(readFileSync(join(root, "dist-wasm", wheel))), "wheel");
py.FS.mkdir("/tests");
for (const f of readdirSync(join(root, "tests")).filter((f) => f.endsWith(".py"))) {
  py.FS.writeFile(`/tests/${f}`, readFileSync(join(root, "tests", f)));
}
const status = await py.runPythonAsync(`
import sys, pytest, fast_spsolve
print(sys.platform, sys.version, fast_spsolve.__version__)
int(pytest.main(["-q", "-p", "no:cacheprovider", "/tests"]))
`);
process.exit(status);
