"""Tests for skill_models.py."""
import tempfile
import unittest
from pathlib import Path

import skill_models


class SkillModels(unittest.TestCase):
    def test_repo_skills_keep_mythos(self):
        self.assertEqual(skill_models.problems(), [])

    def test_renamed_model_is_caught(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for rel, line in skill_models.REQUIRED.items():
                (root / rel).parent.mkdir(parents=True)
                (root / rel).write_text(line.replace("Mythos", "Opus") + "\n", encoding="utf-8")
            self.assertEqual(len(skill_models.problems(root)), 2)


if __name__ == "__main__":
    unittest.main()
