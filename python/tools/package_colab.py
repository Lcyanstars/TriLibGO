"""Build the Colab source ZIP and a standalone notebook with the same sources."""

import base64
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    target = root / "artifacts/colab/trilibgo-rl.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    sources = [
        root / "python/__init__.py",
        root / "python/tools/render_training_report.py",
        root / "python/requirements-train.txt",
        *sorted((root / "python/rl").glob("*.py")),
    ]
    for name in ("honeycomb_side3", "gumbel_side3", "gumbel_neutral"):
        sources.append(root / f"python/rl/configs/{name}.json")
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(path, path.relative_to(root))
    print(target)

    notebook = json.loads((root / "python/rl/colab.ipynb").read_text(encoding="utf-8"))
    cells = {cell["id"]: cell for cell in notebook["cells"]}
    cells["trilibgo-0"]["source"] = [
        "# 三气围棋 · 单卡自博弈（独立版）\n",
        "已内嵌训练源码。选择 GPU 运行时后按顺序运行，默认训练两轮。"
        "最后一个单元下载结果。跨会话续训时可将 output 改到已挂载的云盘目录。"
    ]
    setup = cells["trilibgo-1"]
    code = "".join(setup["source"])
    upload = "uploaded = files.upload()\narchive, = uploaded\n"
    if upload not in code:
        raise ValueError("Colab upload cell changed. Update the standalone notebook builder.")
    payload = base64.b64encode(target.read_bytes()).decode("ascii")
    embedded = (
        "from base64 import b64decode\nfrom io import BytesIO\n"
        f"archive = BytesIO(b64decode({payload!r}))\n"
    )
    setup["source"] = code.replace(upload, embedded).splitlines(keepends=True)
    setup["metadata"]["cellView"] = "form"
    setup["source"].insert(0, "#@title 检查 GPU 并解压内嵌训练源码\n")
    standalone = target.with_name("TriLibGo.ipynb")
    standalone.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(standalone)


if __name__ == "__main__":
    main()
