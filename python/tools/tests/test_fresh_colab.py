import ast
import unittest
from pathlib import Path
from unittest.mock import patch

from python.tools.package_fresh_colab import build_fresh


class FreshColabTests(unittest.TestCase):
    def test_default_path_distills_new_student_and_trains_120(self):
        with patch("python.tools.package_distill_colab.compact_teacher", return_value=b"teacher"):
            nb = build_fresh(Path(__file__).resolve().parents[3], "teacher.zip")
        cells = {c["id"]: "".join(c["source"]) for c in nb["cells"]}
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                ast.parse(cells[cell["id"]])
        self.assertIn('resume_path = ""', cells["settings"])
        self.assertIn("python.rl.tensor_distill", cells["train"])
        train = cells["selfplay"]
        self.assertIn("str(120-offset)", train)
        self.assertIn('"--value-objective", "bce"', train)
        self.assertIn('"--match-round", "20"', train)
        self.assertIn('"--distill-from"', train)
        self.assertIn('"--stable-komi"', train)
        self.assertNotIn("\ufffd", "".join(cells.values()))
