"""Check relative links and runnable examples after moving project files."""
import re
import unittest
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


class DocumentationTests(unittest.TestCase):
    def test_local_links_and_commands(self):
        pages = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
        for page in pages:
            text = page.read_text(encoding="utf-8")
            for link in re.findall(r"\]\(([^\s)]+)", text):
                url = urlsplit(link)
                if url.scheme or url.netloc or not url.path:
                    continue
                with self.subTest(page=page.name, link=link):
                    target = (page.parent / unquote(url.path)).resolve()
                    self.assertTrue(target.is_relative_to(ROOT))
                    self.assertTrue(target.exists(), str(target))
            for name in re.findall(r"python3? -m (experiments\.[\w.]+)", text):
                with self.subTest(page=page.name, module=name):
                    source = ROOT.joinpath(*name.split(".")).with_suffix(".py")
                    self.assertTrue(source.is_file(), str(source))

    def test_quick_start(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        code = text.split("```python\n", 1)[1].split("```", 1)[0]
        compile(code, "README.md", "exec")
