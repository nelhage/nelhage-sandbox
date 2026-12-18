#!/usr/bin/env python3
"""Convert the Lean 4 API reference (https://lean-lang.org/doc/api/) into a
Dash docset.

The docs are produced by doc-gen4, via the CI in
https://github.com/leanprover/lean4-api-docs. That workflow uploads its output
as a `github-pages` Actions artifact, so we can usually avoid building the docs
ourselves. Sources, in order of preference:

  --source artifact  Download the most recent unexpired `github-pages` artifact
                     from leanprover/lean4-api-docs (needs an authenticated
                     `gh`). Artifacts are kept for only one day, and the
                     workflow runs every week or two, so this often fails.
  --source mirror    Crawl https://lean-lang.org/doc/api/ directly.
  --source auto      (default) try `artifact`, fall back to `mirror`.
  --input PATH       Use an already-downloaded artifact .zip / .tar, or a
                     directory containing the built docs.
"""

import html
import http.client
import io
import json
import re
import shutil
import sqlite3
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Literal
from urllib.parse import quote, unquote, urljoin, urlparse
from xml.sax.saxutils import escape

REPO = "leanprover/lean4-api-docs"
SITE_URL = "https://lean-lang.org/doc/api/"
DECL_DATA = "declarations/declaration-data.bmp"
RETRIES = 6

INFO_TEMPLATE = """\
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key>
    <string>{id}</string>
    <key>CFBundleName</key>
    <string>{name}</string>
    <key>DocSetPlatformFamily</key>
    <string>{platform}</string>
    <key>dashIndexFilePath</key>
    <string>index.html</string>
    <key>DashDocSetFamily</key>
    <string>dashtoc</string>
    <key>DashDocSetFallbackURL</key>
    <string>{fallback}</string>
    <key>isDashDocset</key>
    <true/>
    <key>isJavaScriptEnabled</key>
    <true/>
</dict>
</plist>
"""

# doc-gen4 declaration kinds -> Dash entry types
# (https://kapeli.com/docsets#supportedentrytypes)
KIND_TYPES = {
    "def": "Function",
    "opaque": "Function",
    "theorem": "Statement",
    "axiom": "Constant",
    "inductive": "Type",
    "structure": "Struct",
    "class": "Class",
    "instance": "Instance",
    "ctor": "Constructor",
}


# --------------------------------------------------------------------------
# Fetching the docs


def fetch_artifact(dest: Path) -> None:
    """Download and unpack the latest `github-pages` artifact into `dest`."""
    out = subprocess.check_output(
        [
            "gh",
            "api",
            f"repos/{REPO}/actions/artifacts?name=github-pages&per_page=20",
        ]
    )
    artifacts = [
        a
        for a in json.loads(out)["artifacts"]
        if not a["expired"] and a["workflow_run"]["head_branch"] == "main"
    ]
    if not artifacts:
        raise RuntimeError(f"No unexpired github-pages artifacts in {REPO}")
    art = max(artifacts, key=lambda a: a["created_at"])
    print(f"Downloading artifact {art['id']} from {art['created_at']}...")
    data = subprocess.check_output(
        ["gh", "api", f"repos/{REPO}/actions/artifacts/{art['id']}/zip"]
    )
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        with zf.open("artifact.tar") as tf:
            with tarfile.open(fileobj=tf, mode="r|") as tar:
                tar.extractall(dest, filter="data")


def unpack_input(path: Path, dest: Path) -> None:
    if path.is_dir():
        shutil.copytree(path, dest, dirs_exist_ok=True)
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            if "artifact.tar" in zf.namelist():
                with zf.open("artifact.tar") as tf:
                    with tarfile.open(fileobj=tf, mode="r|") as tar:
                        tar.extractall(dest, filter="data")
            else:
                zf.extractall(dest)
    elif tarfile.is_tarfile(path):
        with tarfile.open(path) as tar:
            tar.extractall(dest, filter="data")
    else:
        raise ValueError(f"Don't know how to unpack {path}")

    # Allow for archives with a single top-level directory.
    if not (dest / DECL_DATA).exists():
        candidates = [p.parent.parent for p in dest.glob(f"**/{DECL_DATA}")]
        if len(candidates) != 1:
            raise ValueError(f"Could not find {DECL_DATA} in {path}")
        tmp = dest.with_name(dest.name + ".tmp")
        candidates[0].rename(tmp)
        shutil.rmtree(dest)
        tmp.rename(dest)


LINK_RE = re.compile(r"""(?:href|src)="([^"]*)\"""")
IMPORT_RE = re.compile(r"""(?:import|from)\s*\(?\s*["'](\.[^"']+)["']""")


def mirror_site(dest: Path, base: str = SITE_URL, jobs: int = 8) -> None:
    """Crawl the site under `base`, saving every same-site page into `dest`."""
    base_path = urlparse(base).path

    def local_path(url: str) -> str | None:
        p = urlparse(url)
        if p.netloc != urlparse(base).netloc or not p.path.startswith(base_path):
            return None
        rel = unquote(p.path[len(base_path) :])
        if rel == "" or rel.endswith("/"):
            rel += "index.html"
        rel = str(PurePosixPath(rel))
        if rel.startswith(".."):
            return None
        return rel

    def fetch(rel: str) -> list[str]:
        url = base + quote(rel)
        for attempt in range(RETRIES):
            try:
                with urllib.request.urlopen(url, timeout=60) as resp:
                    body = resp.read()
                break
            except urllib.error.HTTPError as ex:
                if ex.code == 404:
                    # Mostly broken relative links inside docstrings.
                    missing.append(rel)
                    return []
                if attempt == RETRIES - 1:
                    raise
            except (OSError, http.client.HTTPException):
                if attempt == RETRIES - 1:
                    raise
            time.sleep(2**attempt)
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(body)

        links = []
        if rel.endswith(".html"):
            links = LINK_RE.findall(body.decode("utf-8", "replace"))
        elif rel.endswith(".js"):
            links = IMPORT_RE.findall(body.decode("utf-8", "replace"))
        return [urljoin(url, link) for link in links]

    seen: set[str] = set()
    missing: list[str] = []
    frontier = [
        "references.html",
        "references.bib",
        "index.html",
        "navbar.html",
        "search.html",
        "find/index.html",
        "find/find.js",
        DECL_DATA,
    ]
    with ThreadPoolExecutor(jobs) as pool:
        while frontier:
            batch = [r for r in dict.fromkeys(frontier) if r not in seen]
            seen.update(batch)
            frontier = []
            if not batch:
                break
            print(f"Mirroring {len(batch)} files ({len(seen)} total)...")
            for urls in pool.map(fetch, batch):
                for u in urls:
                    rel = local_path(u)
                    if rel is not None and rel not in seen:
                        frontier.append(rel)
            # Make sure every module page is fetched, even if the crawl
            # wouldn't otherwise reach it.
            if DECL_DATA in batch and (dest / DECL_DATA).exists():
                data = json.loads((dest / DECL_DATA).read_text())
                for mod in data["modules"].values():
                    frontier.append(local_path(urljoin(base, mod["url"])))
            frontier = [r for r in frontier if r is not None]
    if missing:
        print(f"Skipped {len(missing)} broken links (404).")


# --------------------------------------------------------------------------
# Building the docset


def doclink_path(link: str) -> str:
    return link.removeprefix("./")


def dash_anchor(type: str, name: str) -> str:
    return (
        f'<a name="//apple_ref/cpp/{type}/{quote(name, safe="")}" '
        'class="dashAnchor"></a>'
    )


def build_index(docdir: Path, dbpath: Path) -> dict[str, dict[str, str]]:
    """Write the search index; return {page: {anchor id: dash type}}."""
    data = json.loads((docdir / DECL_DATA).read_text())

    rows: list[tuple[str, str, str]] = []
    anchors: dict[str, dict[str, str]] = {}

    for name, decl in data["declarations"].items():
        type = KIND_TYPES.get(decl["kind"], "Function")
        path = doclink_path(decl["docLink"])
        rows.append((name, type, path))
        page, _, frag = path.partition("#")
        anchors.setdefault(page, {})[frag] = type

    for name, mod in data["modules"].items():
        path = doclink_path(mod["url"])
        if (docdir / path).exists():
            rows.append((name, "Module", path))

    # Tactics: <div id="Lean.Parser.Tactic.foo"><div id="userName-foo">
    tactics = docdir / "tactics.html"
    if tactics.exists():
        tactic_re = re.compile(r'<div id="([^"]+)"><div id="userName-([^"]+)">')
        for m in tactic_re.finditer(tactics.read_text()):
            frag, user_name = m.groups()
            rows.append((html.unescape(user_name), "Procedure", f"tactics.html#{frag}"))

    for title, page in [
        ("Foundational types", "foundational_types.html"),
        ("Tactics", "tactics.html"),
        ("References", "references.html"),
    ]:
        if (docdir / page).exists():
            rows.append((title, "Guide", page))

    db = sqlite3.connect(dbpath)
    db.executescript("""\
    CREATE TABLE searchIndex(id INTEGER PRIMARY KEY, name TEXT, type TEXT, path TEXT);
    CREATE UNIQUE INDEX anchor ON searchIndex (name, type, path);
    """)
    db.executemany(
        "INSERT OR IGNORE INTO searchIndex (name, type, path) VALUES (?, ?, ?)",
        rows,
    )
    db.commit()
    db.close()
    print(f"Indexed {len(rows)} entries.")
    return anchors


DECL_DIV_RE = re.compile(r'<div class="decl" id="([^"]+)">')


def rewrite_page(path: Path, anchors: dict[str, str]) -> None:
    text = path.read_text()
    orig = text

    # Link to the directory index explicitly; file:// URLs don't resolve it.
    text = text.replace('href="./"', 'href="./index.html"')

    if anchors:

        def add_anchor(m: re.Match) -> str:
            name = html.unescape(m.group(1))
            type = anchors.get(name)
            if type is None:
                return m.group(0)
            return m.group(0) + dash_anchor(type, name)

        text = DECL_DIV_RE.sub(add_anchor, text)

    if text != orig:
        path.write_text(text)


def main(
    outpath: Path = Path("Lean4.docset"),
    *,
    source: Literal["auto", "artifact", "mirror"] = "auto",
    input: Path | None = None,
    overwrite: bool = False,
    bundle_id: str = "lean4",
    bundle_name: str = "Lean 4",
    bundle_platform: str = "lean",
    jobs: int = 8,
):
    """Build a Dash docset for the Lean 4 API reference.

    Parameters
    ----------
    outpath
        Where to write the .docset bundle.
    source
        Where to get the docs from, if --input is not given.
    input
        A downloaded `github-pages` artifact (.zip), a .tar, or a directory of
        already-built doc-gen4 output.
    jobs
        Parallel downloads when mirroring.
    """
    if outpath.exists():
        if not overwrite:
            raise ValueError(
                f"Output path {outpath} exists, and --overwrite was not passed!"
            )
        shutil.rmtree(outpath)

    contents = outpath / "Contents"
    docdir = contents / "Resources/Documents"
    docdir.mkdir(parents=True)

    if input is not None:
        unpack_input(input, docdir)
    else:
        fetched = False
        if source in ("auto", "artifact"):
            try:
                fetch_artifact(docdir)
                fetched = True
            except (RuntimeError, subprocess.CalledProcessError, OSError) as ex:
                if source == "artifact":
                    raise
                print(f"Could not fetch CI artifact ({ex}); mirroring site...")
                shutil.rmtree(docdir)
                docdir.mkdir()
        if not fetched:
            mirror_site(docdir, jobs=jobs)

    if not (docdir / DECL_DATA).exists():
        raise RuntimeError(f"{DECL_DATA} missing; is this doc-gen4 output?")

    print("Building search index...")
    anchors = build_index(docdir, contents / "Resources/docSet.dsidx")

    print("Rewriting pages...")
    with ThreadPoolExecutor() as pool:
        list(
            pool.map(
                lambda p: rewrite_page(
                    p, anchors.get(p.relative_to(docdir).as_posix(), {})
                ),
                docdir.rglob("*.html"),
            )
        )

    info = {
        "id": bundle_id,
        "name": bundle_name,
        "platform": bundle_platform,
        "fallback": SITE_URL,
    }
    (contents / "Info.plist").write_text(
        INFO_TEMPLATE.format(**{k: escape(v) for k, v in info.items()})
    )
    print(f"Wrote {outpath}")


if __name__ == "__main__":
    import cyclopts

    cyclopts.run(main)
