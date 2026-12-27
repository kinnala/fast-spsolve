"""Write LICENSES/rust-crates.txt: the notices of the Rust crates in the wheels.

    python scripts/rust_licenses.py

Run it after changing the dependencies. It covers the crates that are linked
into the Python extension on any platform, not those only used while building.
"""

import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).parent.parent
HEADER = """\
The compiled Python extension of fast-spsolve contains the Rust crates below and
parts of the Rust standard library (https://github.com/rust-lang/rust, MIT or
Apache-2.0, copyright The Rust Project contributors). Those that offer a choice
of licenses are used under the MIT license; the text of the Apache License is in
Apache-2.0.txt. Written by scripts/rust_licenses.py.
"""

command = ["cargo", "metadata", "--format-version", "1", "--features", "python"]
metadata = json.loads(subprocess.run(command, cwd=ROOT, check=True, capture_output=True).stdout)
packages = {p["id"]: p for p in metadata["packages"]}
nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}


def is_macro(package):
    return any("proc-macro" in target["kind"] for target in package["targets"])


linked, stack = set(), [metadata["resolve"]["root"]]
while stack:
    for dep in nodes[stack.pop()]["deps"]:
        normal = any(kind["kind"] is None for kind in dep["dep_kinds"])
        if normal and dep["pkg"] not in linked and not is_macro(packages[dep["pkg"]]):
            linked.add(dep["pkg"])
            stack.append(dep["pkg"])

texts = {}  # license text -> crates
for package in sorted((packages[i] for i in linked), key=lambda p: p["name"]):
    folder = pathlib.Path(package["manifest_path"]).parent
    files = [folder / "LICENSE-MIT", folder / "LICENSE"]
    text = next((f.read_text().strip() for f in files if f.exists()), None)
    if text is None:
        authors = ", ".join(a.split(" <")[0] for a in package["authors"]) or "its authors"
        text = f"(The crate comes without a license file. Authors: {authors}.)"
    title = f"{package['name']} {package['version']} ({package['license']})\n    {package['repository']}"
    texts.setdefault(text, []).append(title)

line = "\n" + "=" * 80 + "\n"
parts = [HEADER] + ["\n".join(crates) + "\n\n" + text + "\n" for text, crates in texts.items()]
(ROOT / "LICENSES" / "rust-crates.txt").write_text(line.join(parts), newline="\n")
