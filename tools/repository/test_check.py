"""Regression checks for GitHub navigation and synchronized examples."""
import unittest
from check import links, paired


class Checks(unittest.TestCase):
    def test_fragments(self):
        pages = {"README.md": "[Go](docs/a.md#中文-入口)", "docs/a.md": "## 中文 入口"}
        self.assertEqual(list(links(pages, set(pages))), [])
        pages["README.md"] = "[Old](docs/a.md#lost)"
        self.assertRegex(next(links(pages, set(pages))), "missing anchor")

    def test_paths_are_case_sensitive(self):
        pages = {"README.md": "[Go](Docs/a.md)"}
        self.assertRegex(next(links(pages, {"docs/a.md"})), "missing file")

    def test_ignore_sample_links_in_fences(self):
        pages = {"README.md": "~~~md\n[example](no-such-file)\n~~~"}
        self.assertEqual(list(links(pages, set(pages))), [])

    def test_language_pair(self):
        en = "# Title\n[中文](README.zh-CN.md)\n~~~sh\nrun\n~~~\n| Q♠ | 1.2 |"
        zh = en.replace("Title", "标题").replace("README.zh-CN", "README")
        self.assertEqual(list(paired(en, zh)), [])
        for token in ("run", "1.2", "README.md", "#"):
            self.assertTrue(list(paired(en, zh.replace(token, "changed"))))


if __name__ == "__main__":
    unittest.main()
