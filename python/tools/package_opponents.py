"""Build the standalone CPU opponent kit from the repository root."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[2]
NAME = "TriLibGo-R240-R120"
MODULES = (
    "__init__", "config", "endgame", "game", "gui_player", "model",
    "tensor_fusion", "tensor_game", "tensor_kernels", "tensor_search", "topology",
)


def release_files() -> dict[str, bytes]:
    # Ship only the public main line and the two GUI state dictionaries.
    files = [
        "CMakeLists.txt", "LICENSE", "tests/core_tests.cpp", "python/__init__.py",
        "python/tools/verify_opponents.py", "records/r120_vs_human_white.jsonl",
        *(f"python/rl/{module}.py" for module in MODULES),
    ]
    sources = subprocess.check_output(
        ["git", "ls-files", "--", "include/trilibgo/*.h", "src/*.h", "src/*.cpp"],
        cwd=ROOT, text=True, encoding="utf-8",
    )
    files.extend(sources.splitlines())
    data = {name: (ROOT / name).read_bytes().replace(b"\r\n", b"\n") for name in files}
    data["README.md"] = (ROOT / "docs/opponents.md").read_text(encoding="utf-8").encode()
    for name in ("artifacts/tensor/gui/r120.pt", "artifacts/tensor/gui/r240.pt"):
        data[name] = (ROOT / name).read_bytes()
    data["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data[name]).hexdigest()}  {name}\n" for name in sorted(data)
    ).encode()
    return data


def main() -> None:
    output = ROOT / "artifacts/tensor/releases"
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{NAME}.zip"
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        archive = Path(tmp) / target.name
        with ZipFile(archive, "w") as bundle:
            for name, content in sorted(release_files().items()):
                bundle.writestr(ZipInfo(f"{NAME}/{name}"), content, compress_type=ZIP_DEFLATED)
        with ZipFile(archive) as bundle:
            bundle.extractall(tmp)
        subprocess.run(
            [sys.executable, "-E", "-B", "-m", "python.tools.verify_opponents"],
            cwd=Path(tmp) / NAME, check=True,
        )
        archive.replace(target)
    print(f"{hashlib.sha256(target.read_bytes()).hexdigest()}  {target}")


if __name__ == "__main__":
    main()
