"""Render a standalone scoring comparison from the audit and continuation files."""
import argparse
import json
from pathlib import Path

from python.rl.topology import BoardTopology


def render(base: Path):
    data = json.loads((base / "endings.json").read_text(encoding="utf-8"))
    topology = BoardTopology(data["side"])
    data["points"] = [[round(p.x, 5), round(p.y, 5), topology.labels[i]]
                      for i, p in enumerate(topology.positions)]
    data["edges"] = topology.adjacency
    for item in json.loads((base / "model40.continuation.json").read_text(encoding="utf-8")):
        if "final" in item:
            for r, other in zip((r for r in data["rows"] if r["end"] == "max_moves"), item["final"], strict=True):
                assert (r["iteration"], r["game"]) == (other["iteration"], other["game"])
                r[item["mode"]] = other
    template = Path(__file__).with_name("endings.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    (base / "report.html").write_text(template.replace("__PAYLOAD__", payload), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path, nargs="?", default=Path("artifacts/audit"))
    render(parser.parse_args().base)
