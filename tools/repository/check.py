"""Check repository-local Markdown, paired homepages and public artifact boundaries."""
import ast
from pathlib import Path, PurePosixPath
import posixpath
import re
import subprocess
import unicodedata
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
LINK = re.compile(r'\]\(([^)\s]+)(?:\s+"[^"]*")?\)')
HEADING = re.compile(r"^(#{1,6})\s+(.+)$", re.M)
FENCE = re.compile(r"^(`{3,}|~{3,})[^\n]*\n(.*?)^\1\s*$", re.M | re.S)


def anchors(body):
    found = set(re.findall(r'<a\s+(?:name|id)=["\']([^"\']+)', body))
    for _, title in HEADING.findall(body):
        text = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", title.lower())
        base = "".join(c for c in text if c in " -_" or unicodedata.category(c)[0] in "LN").replace(" ", "-")
        slug = base
        i = 0
        while slug in found:
            i += 1
            slug = f"{base}-{i}"
        found.add(slug)
    return found


def links(documents, paths):
    pages = {p: FENCE.sub("", body) for p, body in documents.items()}
    indexes = {p: anchors(body) for p, body in pages.items()}
    dirs = {str(d) for p in paths for d in PurePosixPath(p).parents}
    for name, body in pages.items():
        for raw in LINK.findall(body):
            url = urlsplit(raw)
            if url.scheme in ("http", "https", "mailto"):
                continue
            if url.scheme or url.netloc or url.path.startswith("/"):
                yield f"{name}: non-portable link {raw}"
                continue
            target = posixpath.normpath(posixpath.join(posixpath.dirname(name), unquote(url.path))) if url.path else name
            if target not in paths and target not in dirs:
                yield f"{name}: missing file {raw}"
            elif url.fragment and target in indexes and unquote(url.fragment) not in indexes[target]:
                yield f"{name}: missing anchor {raw}"


def paired(a, b):
    if "](README.zh-CN.md)" not in a or "](README.md)" not in b:
        yield "Homepages must link to each other."
    if [h for h, _ in HEADING.findall(a)] != [h for h, _ in HEADING.findall(b)]:
        yield "Match the heading levels of both homepages."
    if FENCE.findall(a) != FENCE.findall(b):
        yield "Quick-start commands differ between homepages."
    def metric_rows(body):
        return [re.findall(r"\d+(?:\.\d+)?", line) for line in body.splitlines()
                if line.startswith("|") and any(s in line for s in ("Q♠", "8♥"))]
    if metric_rows(a) != metric_rows(b):
        yield "Published result rows differ between homepages."


def boundaries(paths):
    for path in sorted(paths):
        p = ROOT / path
        if p.suffix in {".rlp", ".partial", ".dll", ".exe", ".pyc"} or ".riverline" in PurePosixPath(path).parts:
            yield f"Local artifact: {path}"
        if path.startswith(("research/results/", "benchmarks/tts/")) and p.suffix == ".json":
            text = p.read_text(encoding="utf-8")
            if re.search(r'GPU-[0-9a-fA-F]{8}-|"(?:device_uuid|deviceUuid|pid)"\s*:|[A-Za-z]:[\\/](?:Users|poker)[\\/]', text):
                yield f"Review machine-specific fields: {path}"
        if path.startswith("cuda/worker/") and p.suffix == ".py":
            for node in ast.walk(ast.parse(p.read_bytes())):
                if isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    imports = [node.module or ""]
                else:
                    continue
                if any(m.split(".")[0] in {"benchmarks", "research"} for m in imports):
                    yield f"{path}:{node.lineno}: worker imports experiment code"


def main():
    raw = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT)
    paths = {p for p in raw.decode().split("\0") if p and (ROOT / p).is_file()}
    docs = {p: (ROOT / p).read_text(encoding="utf-8-sig") for p in paths if p.endswith(".md")}
    problems = [*links(docs, paths), *paired(docs["README.md"], docs["README.zh-CN.md"]), *boundaries(paths)]
    if problems:
        raise SystemExit("\n".join(sorted(set(problems))))
    print(f"Checked {len(docs)} Markdown pages, homepage parity and artifact boundaries.")


if __name__ == "__main__":
    main()
