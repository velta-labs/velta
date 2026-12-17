"""Release metadata, public documentation and benchmark failure contracts."""

import re
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def markdown(path):
    # Examples in fenced blocks can contain Markdown-like syntax.
    return re.sub(r"^```.*?^```.*?$", "", path.read_text(), flags=re.M | re.S)


def anchors(path):
    ids = set()
    for title in re.findall(r"^#{1,6}\s+(.+)$", markdown(path), re.M):
        slug = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
        anchor = slug
        i = 0
        while anchor in ids:
            i += 1
            anchor = f"{slug}-{i}"
        ids.add(anchor)
    return ids


class TestLaunchHygiene(unittest.TestCase):
    def test_versions(self):
        for name in ("pyproject.toml", "packaging/cuda/pyproject.toml"):
            # Also works on Python 3.10 without a TOML dependency.
            project = (ROOT / name).read_text().split("[project]\n")[1].split("\n[")[0]
            self.assertEqual(
                re.findall(r'^version = "(.+)"$', project, re.M), ["0.1.0"]
            )
            if name.startswith("packaging/"):
                self.assertIn('dependencies = ["velta==0.1.0"]', project)
        self.assertRegex(
            (ROOT / "runtime/velta.h").read_text(),
            r'(?m)^#define VELTA_VERSION "0\.1\.0"$',
        )
        self.assertRegex(
            (ROOT / "examples/ros2_velta_node/package.xml").read_text(),
            r"<version>0\.1\.0</version>",
        )

    def test_documentation_links(self):
        documents = [
            ROOT / "README.md",
            ROOT / "CHANGELOG.md",
            ROOT / "CONTRIBUTING.md",
            ROOT / "AGENTS.md",
            *ROOT.glob("docs/*.md"),
            ROOT / "bench/README.md",
            ROOT / "packaging/cuda/README.md",
            ROOT / "examples/ros2_velta_node/README.md",
        ]
        for doc in documents:
            links = re.findall(
                r"(?:\]\(|^\[[^\]]+\]:\s*)<?([^\s)>]+)", markdown(doc), re.M
            )
            for href in links:
                link = urlsplit(href)
                if link.scheme or link.netloc:
                    continue
                with self.subTest(document=doc.name, link=href):
                    target = (
                        (doc.parent / unquote(link.path)).resolve()
                        if link.path
                        else doc
                    )
                    self.assertTrue(
                        target.is_relative_to(ROOT) and target.exists(), href
                    )
                    if link.fragment and target.suffix == ".md":
                        self.assertIn(unquote(link.fragment), anchors(target))

    def test_public_tree(self):
        if not (ROOT / ".git").exists():
            self.skipTest("tracked files require a Git checkout")
        files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
        forbidden = re.compile(
            rb"/(?:home|Users)/|\.local/share[/]velta\b|\bvelta[-_](?:accel\w*|private|internal)\b"
            rb"|\b(?:delegated\s+tasks|sub[- ]?agents?|orchestrat(?:ion|or)|living\s+handoff)\b"
            rb"|\b(?:gpt-[4-9]|gemini\s+\d|opus\s+\d)|\bstage\s+[A-Z]?\d+[a-z]?\b",
            re.I,
        )
        for name in files.decode().split("\0"):
            path = ROOT / name
            if path.is_file():
                with self.subTest(file=name):
                    self.assertIsNone(forbidden.search(path.read_bytes()))

    def test_missing_workload(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "run.json"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "bench.bench",
                    "--suite",
                    "models",
                    "--data-dir",
                    tmp,
                    "--save",
                    output,
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("missing inputs", result.stderr)
            self.assertFalse(output.exists())

    def test_empty_run(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from bench import bench; bench.results = lambda *args: (); bench.main()",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no workloads ran", result.stderr)
