#!/usr/bin/env python3
"""Check a repository's AGENTS.md against the repository: what the file names must exist.

    python check_agents_md.py [--root DIR] [--file AGENTS.md] [--assume PATH ...] [-q]

It goes with the AGENTS.md template (version 1): the standard library alone, Python 3.9 or
newer, no build and no import of the project, so it runs in any CI job in seconds. Exit status
0 without findings, 1 with findings, 2 when the file cannot be read, `git ls-files` fails in a
Git checkout, or AGENTS_MD_SITE_PATTERN is not a valid regular expression.

The files are Git's tracked files. Outside a Git checkout the folder is walked instead ("walk
mode" in the summary), without hidden folders (but CI's), environments and build folders.

Form
  F1  the keep-current sentence is in the first 12 lines
  F2  the last line names the template's version and the modules used; the core's headings and
      those modules' headings are there, in the template's order, and no other module's
  F3  at most 250 lines and 16 KiB (a note above 200 lines)
  F4  no `@name` outside code (some tools read `@path` as an import of that file)
  F5  no CLAUDE.md, .claude/CLAUDE.md, CLAUDE.local.md or AGENTS.override.md in the tree (tools
      read them in place of AGENTS.md), except a CLAUDE.md whose first line imports AGENTS.md
  F6  no home folders, private addresses or e-mail addresses (a Git SSH address such as
      git@host: is not one); AGENTS_MD_SITE_PATTERN, a regular expression kept outside the
      repository and matched without regard to case, adds a site's own names
References: what the file names exists
  R1  paths in inline code, in command blocks (sh, bash, shell, console, ...) and in the first
      column of text blocks
  R2  environment variables: named in a tracked file that is not Markdown (or a common one)
  R3  `python -m <module>`, dotted names of the repository's own Python packages, and the
      `from x import y` lines of python blocks
  R4  pytest markers, pip extras (in pip install commands), CMake options (-DNAME on a cmake
      command line; CMake's own CMAKE_* variables are taken as known), Maven profiles (-Pname)
Closed sets: what the repository declares is named in the file
  C1  every console script, pip extra, pytest marker and workflow file
  C2  the release the file says it was checked against is the project's version (unless that
      is a dev version, or the project has none): _version.py, [project] version in
      pyproject.toml, setup.py, CMake's project() or pom.xml

`<!-- check-agents-md: ignore TOKEN ... -->` in the file leaves those tokens out of R1 to R4 and
C1, and an e-mail-like token out of F6.

CHECK_VERSION is this script's own version: the repositories' copies are the same script, and
TEMPLATE_VERSIONS are the template versions it knows (a file that declares another fails F2).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

# the modules of the template (name: heading), and every heading in the template's order
MODULES = {
    "data": "### Data and models",
    "app": "### Run it",
    "gpu": "### GPU",
    "compute": "### Threads and memory",
    "jobs": "### Jobs and schedulers",
}
ORDER = [
    "## What this is",
    "## Use it",
    "### Install and check",
    "### Data and models",
    "### Run it",
    "### Main entry points",
    "### Environment variables and settings",
    "### GPU",
    "### Threads and memory",
    "### Jobs and schedulers",
    "### Limits and pitfalls",
    "## Work on it",
    "### Layout",
    "### Build",
    "### Test",
    "### Tests that CI does not run",
    "### CI",
    "### Conventions",
    "### Releases",
    "## Never",
]
CHECK_VERSION = "1"
TEMPLATE_VERSIONS = {"1"}
KEEP = "**Keep this file current.**"
MAX_LINES, TARGET_LINES, MAX_BYTES = 250, 200, 16384
EXTS = {
    "md", "py", "toml", "yml", "yaml", "txt", "json", "sh", "cmake", "cpp", "h", "m", "xml",
    "cfg", "def", "java", "in", "cu",
}  # fmt: skip
BINARY = (
    ".png", ".tif", ".tiff", ".npz", ".npy", ".mat", ".gz", ".zip", ".jar", ".pth", ".so",
    ".dll", ".dylib", ".pdf", ".ims", ".h5",
)  # fmt: skip
NOT_OURS = {"AGENTS.md", "CLAUDE.md", "CLAUDE.local.md", "AGENTS.override.md"}
FORBIDDEN = ["CLAUDE.md", ".claude/CLAUDE.md", "CLAUDE.local.md", "AGENTS.override.md"]
COMMANDS = {"sh", "bash", "zsh", "shell", "console", "powershell", "pwsh", "ps1", "bat", "cmd"}
WALK_SKIP = {"build", "dist", "target", "__pycache__", "node_modules", "venv", "env", "_deps"}
CI_DIRS = {".github", ".gitlab", ".circleci", ".devcontainer"}  # the hidden folders walked
MAX_READ = 4 << 20  # walk mode: larger files are not read as text
COMMON_ENV = {
    "OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_WAIT_POLICY", "CUDA_VISIBLE_DEVICES",
    "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "CMAKE_BUILD_TYPE", "CMAKE_INSTALL_PREFIX",
    "CMAKE_PREFIX_PATH", "CMAKE_GENERATOR", "CMAKE_CXX_FLAGS", "CMAKE_C_FLAGS",
    "MACOSX_DEPLOYMENT_TARGET", "JAVA_HOME", "CIBW_BUILD", "HF_HOME",
}  # fmt: skip
PRIVATE_NET = r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"
PRIVATE = [
    ("/hom" + "e/[A-Za-z]", "a home folder"),  # (split: this file holds no home path)
    (r"/Users/[A-Za-z]", "a home folder"),
    (r"[A-Za-z]:\\Users\\", "a home folder"),
    (PRIVATE_NET, "a private address"),
    (
        r"(?<![\w.+-])(?!git@[\w.-]+:)[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}",
        "an e-mail address",
    ),
]
DECLARATION = r"<!--\s*agents-md:\s*template\s+(\S+);\s*modules:\s*(.*?)\s*-->"
IGNORE = r"<!--\s*check-agents-md:\s*ignore\s+(.*?)-->"
ENV_TOKEN = r"\$?\{?([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)\}?(?:=.*)?[.,:;]?"
DOTTED = r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+"


class UsageError(Exception):
    """A problem that is not a finding: exit status 2."""


def tracked(root: str) -> tuple[list[str], bool]:
    """The tracked files, and whether the folder was walked instead: Git's list in a Git
    checkout (a failure there is a usage error), else every file but those of hidden folders,
    environments and build folders."""
    if os.path.exists(os.path.join(root, ".git")):
        cmd = ["git", "-C", root, "ls-files", "-z"]
        try:
            r = subprocess.run(cmd, capture_output=True)
        except OSError as e:
            raise UsageError(f"git ls-files: {e}") from e
        if r.returncode:
            err = r.stderr.decode("utf-8", "replace").strip()
            raise UsageError(f"git ls-files failed in {root}: {err}")
        return [f for f in r.stdout.decode("utf-8", "replace").split("\0") if f], False
    files = []
    for folder, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in WALK_SKIP and (d[0] != "." or d in CI_DIRS)]
        for n in names:
            files.append(os.path.relpath(os.path.join(folder, n), root).replace(os.sep, "/"))
    return files, True


def read(root: str, name: str, limit: int | None = None) -> str:
    path = os.path.join(root, name)
    try:
        if limit is not None and os.path.getsize(path) > limit:
            return ""
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def split(text: str) -> tuple[str, list[str], dict[str, list[str]]]:
    """The prose without its code, the inline code spans, and the fenced blocks' lines by
    language (a block without a language counts as sh)."""
    prose: list[str] = []
    blocks: dict[str, list[str]] = {}
    lang = fence = None
    for line in text.splitlines():
        m = re.match(r"\s*(`{3,}|~{3,})\s*([\w+-]*)", line)
        if m and fence is None:
            fence, lang = m.group(1), (m.group(2) or "sh").lower()
        elif m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) and not m.group(2):
            fence = lang = None
        elif fence is None:
            prose.append(line)
        else:
            blocks.setdefault(lang, []).append(line)
    joined = "\n".join(prose)
    span = r"`([^`\n]+(?:\n[^`\n]+)?)`"  # a span may wrap once, at a line break
    inline = [s.replace("\n", " ") for s in re.findall(span, joined)]
    return re.sub(span, " ", joined), inline, blocks


def table(text: str, header: str) -> str:
    """The lines of a TOML table, as far as the next table."""
    m = re.search(r"^\[" + re.escape(header) + r"\]\s*$(.*?)(?=^\[|\Z)", text, re.M | re.S)
    return m.group(1) if m else ""


def project_version(root: str, files: list[str], setup: str) -> str | None:
    for f in files:
        if re.fullmatch(r"(src/)?\w+/_version\.py", f):
            m = re.search(r'__version__\s*=\s*["\']([^"\']+)', read(root, f))
            if m:
                return m.group(1)
    pyproject = read(root, "pyproject.toml") or read(root, "python/pyproject.toml")
    m = re.search(r"^version\s*=\s*['\"](\d[^'\"]*)['\"]", table(pyproject, "project"), re.M)
    if not m:
        m = re.search(r"version\s*=\s*['\"](\d[^'\"]*)['\"]", setup)
    if not m:
        cmake = read(root, "CMakeLists.txt")
        m = re.search(r"project\([^)]*?VERSION\s+([\d.]+)", cmake, re.S)
    if not m:
        pom = read(root, "pom.xml").split("</parent>")[-1]
        m = re.search(r"<artifactId>[^<]+</artifactId>\s*<version>([^<]+)</version>", pom)
    return m.group(1) if m else None


def check(root: str, path: str, assume: list[str]) -> tuple[list[str], list[str], str]:
    """The findings, the notes and a one-line summary for the AGENTS.md at path."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    files, walked = tracked(root)
    fileset = set(files) | set(assume)
    bases = {os.path.basename(f) for f in files}
    dirs = {f.rsplit("/", i)[0] for f in fileset for i in range(1, f.count("/") + 1)}
    prose, inline, blocks = split(text)
    lines = text.splitlines()
    ignore = set(" ".join(re.findall(IGNORE, text, re.S)).split())
    found: list[str] = []
    notes: list[str] = []

    def bad(code: str, what: str) -> None:
        if f"{code}: {what}" not in found:
            found.append(f"{code}: {what}")

    # ---- form
    if KEEP not in "\n".join(lines[:12]):
        bad("F1", f"the first 12 lines do not hold {KEEP!r}")
    heads = [ln.strip() for ln in prose.splitlines() if ln.startswith("#")]
    used: list[str] = []
    m = re.search(DECLARATION, text)
    if not m:
        bad("F2", "no line <!-- agents-md: template N; modules: ... --> (the modules, or none)")
    else:
        if m.group(1) not in TEMPLATE_VERSIONS:
            known = ", ".join(sorted(TEMPLATE_VERSIONS))
            bad("F2", f"template version {m.group(1)}: this check knows {known}")
        used = [w.strip(",") for w in m.group(2).split() if w.strip(",") != "none"]
        for name in used:
            if name not in MODULES:
                bad("F2", f"unknown module {name}: the modules are {', '.join(MODULES)}")
    chosen = {MODULES[n] for n in used if n in MODULES}
    pos = -1
    for h in ORDER:
        if h in MODULES.values() and h not in chosen:
            continue
        if h not in heads:
            bad("F2", f"heading missing: {h}")
        elif heads.index(h) < pos:
            bad("F2", f"heading out of order: {h}")
        else:
            pos = heads.index(h)
    for name, h in MODULES.items():
        if h in heads and name not in used:
            bad("F2", f"{h} is there, but the last line does not name the module {name}")
    size = len(text.encode("utf-8"))
    if len(lines) > MAX_LINES or size > MAX_BYTES:
        bad("F3", f"{len(lines)} lines, {size} bytes: over {MAX_LINES} lines or {MAX_BYTES} bytes")
    elif len(lines) > TARGET_LINES:
        notes.append(f"{len(lines)} lines: above the target of {TARGET_LINES}")
    for m in re.finditer(r"(?:^|[\s(\[])(@[\w./~-]+)", prose):
        bad("F4", f"{m.group(1)} outside code: put it in backticks")
    for name in FORBIDDEN:
        if name in fileset or os.path.exists(os.path.join(root, name)):
            first = (read(root, name).strip().splitlines() or [""])[0].strip()
            # (only the root's CLAUDE.md: an import resolves from the importing file's folder)
            if not (name == "CLAUDE.md" and first == "@AGENTS.md"):
                bad("F5", f"{name} exists: tools would read it in place of AGENTS.md")
    site = os.environ.get("AGENTS_MD_SITE_PATTERN")
    checks = [(re.compile(p), what) for p, what in PRIVATE]
    if site:
        try:
            checks.append((re.compile(site, re.I), "a site's own name"))
        except re.error as e:
            raise UsageError(f"AGENTS_MD_SITE_PATTERN is not a regular expression: {e}") from e
    for pat, what in checks:
        for m in pat.finditer(text):
            if what == "an e-mail address" and m.group(0) in ignore:
                continue
            bad("F6", f"{what}: {m.group(0)!r}")

    # ---- references
    def is_path(tok: str) -> bool:
        if not re.fullmatch(r"[A-Za-z0-9_.\-/]+", tok) or tok in NOT_OURS:
            return False
        if tok.startswith(("/", "-", "..", ".[")):
            return False
        return "/" in tok or ("." in tok and tok.rsplit(".", 1)[-1] in EXTS)

    def check_path(tok: str, where: str) -> None:
        tok = tok.rstrip(".,:;)").lstrip("(")
        if tok in ignore or not is_path(tok):
            return
        t = tok.rstrip("/")
        if t in fileset or t in dirs or ("/" not in t and t in bases):
            return
        bad("R1", f"{tok} ({where}) is not in the repository")

    words = [w for tok in inline for w in tok.split()]
    sh_lines = [ln for lang in COMMANDS for ln in blocks.get(lang, [])]
    sh = [w.strip("\"'") for ln in sh_lines for w in ln.split()]
    for w in words:
        check_path(w, "inline code")
    for w in sh:
        check_path(w, "a command")
    for ln in blocks.get("text", []):
        if ln.strip() and "<" not in ln.split()[0]:
            check_path(ln.split()[0], "the layout")

    code: list[str] = []  # the tracked files that are not Markdown, read once, when needed

    def in_code(name: str) -> bool:
        if not code:
            limit = MAX_READ if walked else None
            texts = [
                read(root, f, limit) for f in files if not f.lower().endswith((".md", *BINARY))
            ]
            code.append("\n".join(texts))
        pat = r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])"
        return re.search(pat, code[0]) is not None

    for w in sorted(set(words + sh)):
        m = re.fullmatch(ENV_TOKEN, w)
        if m and m.group(1) not in ignore | COMMON_ENV and not in_code(m.group(1)):
            bad("R2", f"environment variable {m.group(1)} is named in no tracked file but Markdown")

    packages: dict[str, str] = {}  # the repository's own Python packages: name -> folder
    for f in files:
        m = re.fullmatch(r"((?:src/|python/)?([A-Za-z_]\w*))/__init__\.py", f)
        if m:
            packages.setdefault(m.group(2), m.group(1))

    def missing(dotted: str) -> bool:
        """Whether a dotted name of one of the repository's packages is not found in it."""
        parts = dotted.split(".")
        if parts[0] not in packages or dotted in ignore:
            return False
        base = packages[parts[0]]
        for i, part in enumerate(parts[1:], 1):
            if f"{base}/{part}/__init__.py" in fileset:
                base = f"{base}/{part}"
                continue
            if f"{base}/{part}.py" in fileset:
                rest, source = parts[i + 1 :], read(root, f"{base}/{part}.py")
            else:
                rest, source = [part], read(root, f"{base}/__init__.py")
            return bool(rest) and not re.search(r"\b" + re.escape(rest[0]) + r"\b", source)
        return False

    for m in re.finditer(r"python3? -m ([A-Za-z_][\w.]*)", text):
        if missing(m.group(1)):
            bad("R3", f"python -m {m.group(1)}: no such module in the repository")
    for w in sorted(set(words)):
        w = w.rstrip(".,:;)")
        if re.fullmatch(DOTTED, w) and missing(w):
            bad("R3", f"{w} is not found in the package's sources")
    for ln in blocks.get("python", []):
        m = re.match(r"\s*from ([\w.]+) import ([\w, ]+)", ln)
        for name in m.group(2).replace(" ", "").split(",") if m else []:
            if name and missing(f"{m.group(1)}.{name}"):
                bad("R3", f"from {m.group(1)} import {name}: not found in the package's sources")

    pyproject = read(root, "pyproject.toml") or read(root, "python/pyproject.toml")
    setup = read(root, "python/setup.py") or read(root, "setup.py")
    m = re.search(
        r"^markers\s*=\s*\[(.*?)\]", table(pyproject, "tool.pytest.ini_options"), re.M | re.S
    )
    markers = set(re.findall(r'^\s*["\'](\w+)\s*:', m.group(1), re.M)) if m else set()
    optional = table(pyproject, "project.optional-dependencies")
    extras = set(re.findall(r"^(\w[\w-]*)\s*=", optional, re.M))
    m = re.search(r"extras_require\s*=\s*\{(.*?)\}", setup, re.S)
    extras |= set(re.findall(r"['\"]([\w-]+)['\"]\s*:", m.group(1))) if m else set()
    scripts = set(re.findall(r"^([\w-]+)\s*=", table(pyproject, "project.scripts"), re.M))
    scripts |= set(re.findall(r"['\"]([\w-]+)\s*=\s*[\w.]+:\w+['\"]", setup))
    workflows = {
        os.path.basename(f) for f in files if re.fullmatch(r"\.github/workflows/[^/]+\.ya?ml", f)
    }

    for m in re.finditer(r"pytest[^\n`|]*? -m (\w+)", text):
        if markers and m.group(1) not in markers | ignore:
            bad("R4", f"pytest marker {m.group(1)} is not declared")
    # extras: in pip install commands (command lines and inline code)
    installs = [ln for ln in sh_lines + inline if re.search(r"\bpip3? install\b", ln)]
    used_extras = set()
    for ln in installs:
        rest = re.split(r"\bpip3? install\b", ln, maxsplit=1)[1]
        for m in re.finditer(r"(?:\.|[A-Za-z0-9_.-]+)\[([A-Za-z0-9_,-]+)\]", rest):
            used_extras |= set(m.group(1).split(","))
    for e in sorted(used_extras):
        if extras and e not in extras | ignore:
            bad("R4", f"pip extra [{e}] is not declared")
    build_names = ("CMakeLists.txt", ".cmake", "pyproject.toml", "setup.py")
    build = "\n".join(read(root, f) for f in files if f.endswith(build_names))
    pom = read(root, "pom.xml")
    cmake_words = [w.strip("\"'") for ln in sh_lines + inline if "cmake" in ln for w in ln.split()]
    for w in sorted(set(cmake_words)):
        m = re.fullmatch(r"-D([A-Za-z_]\w*)(?::\w+)?(?:=.*)?", w)
        name = m.group(1) if m else ""
        if m and name not in ignore | COMMON_ENV and not name.startswith("CMAKE_"):
            if not re.search(r"\b" + re.escape(name) + r"\b", build + pom):
                bad("R4", f"-D{name}: no such CMake option or variable")
    for w in sorted(set(sh + words)):
        m = re.fullmatch(r"-P(\w+)", w)
        if m and pom and f"<id>{m.group(1)}</id>" not in pom:
            bad("R4", f"-P{m.group(1)}: no such Maven profile")

    # ---- closed sets
    named = set(words + sh) | {w.rstrip(".,:;)") for w in words + sh} | used_extras
    named |= {w.split("[")[0].strip("\"'") for w in words + sh if "[" in w}
    declared = (("console script", scripts), ("pip extra", extras), ("pytest marker", markers))
    for kind, names in declared:
        for name in sorted(names - named - ignore):
            bad("C1", f"{kind} {name} is declared in the repository and not named in the file")
    for name in sorted(workflows):
        if name not in text:
            bad("C1", f"workflow {name} is not named in the file")
    version = project_version(root, files, setup)
    m = re.search(r"Checked against release `([^`]+)`", text)
    if version and "dev" not in version:
        if not m:
            bad("C2", f'no "Checked against release `{version}`" line')
        elif m.group(1).lstrip("v") != version:
            bad("C2", f"checked against release {m.group(1)}, but the version is {version}")

    summary = (
        f"check {CHECK_VERSION}{', walk mode' if walked else ''}; "
        f"{len(lines)} lines, {size} bytes; modules: {' '.join(used) or 'none'}; "
        f"version {version}; {len(scripts)} scripts, {len(extras)} extras, "
        f"{len(markers)} markers, {len(workflows)} workflows"
    )
    return found, notes, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Check AGENTS.md against the repository.",
        epilog="AGENTS_MD_SITE_PATTERN: a regular expression of a site's own names (hosts, "
        "paths, people), matched without regard to case; kept outside the repository.",
    )
    ap.add_argument("--root", default=".", help="the repository's root (default: here)")
    ap.add_argument("--file", default="AGENTS.md", help="the file (default: AGENTS.md there)")
    ap.add_argument("--assume", nargs="*", default=[], help="paths taken as present")
    ap.add_argument("-q", action="store_true", help="print the findings only")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    path = a.file if os.path.isabs(a.file) else os.path.join(root, a.file)
    try:
        found, notes, summary = check(root, path, a.assume)
    except (OSError, UsageError) as e:
        print(f"check_agents_md: {e}", file=sys.stderr)
        return 2
    if not a.q:
        print(f"{os.path.basename(path)}: {summary}")
        for n in notes:
            print(f"note: {n}")
    for f in found:
        print(f)
    print("no findings" if not found else f"{len(found)} finding(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
