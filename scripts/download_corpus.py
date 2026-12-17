# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "beautifulsoup4>=4.12",
#     "lxml>=5",
#     "huggingface_hub[hf_xet]>=0.34",
#     "pypdf>=5",
#     "requests>=2.31",
# ]
# ///
"""Downloads the raw physics and electronics corpus and keeps it on disk.

Run it on your own machine from the repository root with uv
(https://docs.astral.sh/uv/), which installs the dependencies above on
first use:

    uv run scripts/download_corpus.py all             # every source
    uv run scripts/download_corpus.py wikipedia       # or one at a time
    uv run scripts/download_corpus.py manuals ~/manuals   # optional

Everything goes to `data/corpus/download/` (ignored by git) and stays
there: the full English Wikipedia, FineWeb-Edu shards and the Electronics
Stack Exchange as the original Parquet files, and the textbooks converted
to `textbooks.jsonl`. Only fast hosts are used (Hugging Face's CDN, GitHub,
ibiblio). Downloads resume where they stopped; a finished file is never
fetched again. Nothing is filtered here: the Rust example `build_corpus`
does that in a second step, so filters can change without downloading
again.

| source        | files                                   | on disk  |
|---------------|-----------------------------------------|----------|
| wikipedia     | wikimedia/wikipedia 20231101.en, 41     | 11.6 GB  |
| fineweb       | HuggingFaceFW/fineweb-edu sample-10BT   | 2.15 GB per shard (default 3) |
| stackexchange | HuggingFaceTB/stackexchange_2025_md, electronics | 1.0 GB |
| textbooks     | Lessons in Electric Circuits, OpenStax physics | 40 MB sources, 13 MB text |
| manuals       | your own folder (.pdf .txt .md .html)   | small    |

Manuals end up in `data/`, which git ignores. Never commit them.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path("data/corpus/download")
USER_AGENT = "nn-corpus-builder/0.2 (personal research corpus)"

LEC_URL = "https://ibiblio.org/kuphaldt/electricCircuits/liechtml.tar.gz"
OPENSTAX_REPOS = [
    "https://github.com/openstax/osbooks-university-physics-bundle.git",
    "https://github.com/openstax/osbooks-college-physics-bundle.git",
]
# The AP edition repeats College Physics 2e almost word for word.
OPENSTAX_SKIP = {"college-physics-ap-courses-2e"}

# (Hugging Face dataset, files to fetch, folder under OUT)
WIKIPEDIA = ("wikimedia/wikipedia", ["20231101.en/*.parquet"], "wikipedia")
STACKEXCHANGE = ("HuggingFaceTB/stackexchange_2025_md",
                 ["electronics.stackexchange.com/*.parquet"], "stackexchange")
FINEWEB = "HuggingFaceFW/fineweb-edu"
FINEWEB_SHARDS = 14  # sample/10BT/000_00000.parquet ... 013_00000.parquet


def log(message: str) -> None:
    print(message, flush=True)


class JsonlWriter:
    """Writes documents (id, source, title, text) to a JSON-lines file,
    through a temporary file, so an interrupted run leaves nothing half
    written."""

    def __init__(self, path: Path, source: str):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = path.with_suffix(".jsonl.tmp")
        self.file = self.tmp.open("w", encoding="utf-8")
        self.source = source
        self.docs = 0
        self.chars = 0

    def add(self, doc_id: str, title: str, text: str) -> None:
        text = text.strip()
        if not text:
            return
        record = {"id": f"{self.source}:{doc_id}", "source": self.source,
                  "title": title, "text": text}
        self.file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.docs += 1
        self.chars += len(text)

    def close(self) -> None:
        self.file.close()
        os.replace(self.tmp, self.path)
        log(f"wrote {self.path}: {self.docs} documents, "
            f"{self.chars / 1e6:.1f} M characters")


def size_on_disk(path: Path) -> str:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) \
        if path.is_dir() else path.stat().st_size if path.exists() else 0
    return f"{total / 1e9:.2f} GB"


def download(url: str, dest: Path) -> Path:
    """Downloads `url` to `dest` unless it is there.

    Resumable: an interrupted download is kept as `dest.part` and continued
    from where it stopped. With aria2c installed (`brew install aria2`) it
    uses 8 parallel connections, which is much faster on archive.org.
    """
    import shutil

    import requests

    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"downloading {url}")
    if shutil.which("aria2c"):
        subprocess.run(["aria2c", "--continue=true", "--max-connection-per-server=8",
                        "--split=8", "--min-split-size=10M", "--file-allocation=none",
                        f"--user-agent={USER_AGENT}", "--dir", str(tmp.parent),
                        "--out", tmp.name, url], check=True)
        os.replace(tmp, dest)
        return dest

    for attempt in range(1, 6):
        done = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if done:
            headers["Range"] = f"bytes={done}-"
        try:
            with requests.get(url, stream=True, timeout=60,
                              headers=headers) as response:
                if response.status_code == 416:  # already complete
                    break
                response.raise_for_status()
                if done and response.status_code != 206:
                    done = 0  # the server ignored the range: start over
                total = done + int(response.headers.get("content-length", 0))
                with tmp.open("ab" if done else "wb") as f:
                    # The exact bytes, not decompressed by requests.
                    for chunk in response.raw.stream(1 << 20, decode_content=False):
                        f.write(chunk)
                        done += len(chunk)
                        print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB",
                              end="", flush=True)
            print()
            break
        except (requests.ConnectionError, requests.Timeout,
                requests.exceptions.ChunkedEncodingError) as error:
            log(f"\n  connection lost ({error!r}); resuming, attempt {attempt}")
            time.sleep(min(60, 2 ** attempt))
    else:
        sys.exit(f"download of {url} failed; run again to resume")
    os.replace(tmp, dest)
    return dest


def html_to_text(html: str | bytes) -> str:
    """Visible text of an HTML fragment or page, one block per paragraph."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer", "img",
                     "svg", "form", "noscript"]):
        tag.decompose()
    for li in soup.find_all("li"):
        li.insert_before("\n- ")
    for tag in soup.find_all(["p", "div", "br", "h1", "h2", "h3", "h4",
                              "h5", "h6", "pre", "tr", "blockquote",
                              "ul", "ol", "table"]):
        tag.insert_before("\n")
        tag.insert_after("\n")
    text = soup.get_text()
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


# ---------------------------------------------------------------------------
# Textbooks


def lessons_in_electric_circuits(downloads: Path, out: JsonlWriter) -> None:
    archive = download(LEC_URL, downloads / "liechtml.tar.gz")
    nav = re.compile(r"^(previous|next|contents|index|back to .*)$", re.I)
    with tarfile.open(archive) as tar:
        members = sorted(
            (m for m in tar.getmembers()
             if m.isfile() and m.name.lower().endswith((".html", ".htm"))),
            key=lambda m: m.name,
        )
        for member in members:
            name = member.name
            data = tar.extractfile(member).read()
            text = html_to_text(data)
            lines = [l for l in text.split("\n") if not nav.match(l.strip())]
            text = "\n".join(lines).strip()
            # Table-of-contents and index pages are mostly short link lines.
            if len(text) < 1500:
                continue
            title = text.split("\n", 1)[0][:200]
            out.add(name, title, text)


MATHML = "{http://www.w3.org/1998/Math/MathML}"
CNXML = "{http://cnx.rice.edu/cnxml}"


def mathml_to_text(node: ET.Element) -> str:
    """A readable linear form of a MathML formula: x_1, x^2, (a)/(b)."""
    tag = node.tag.replace(MATHML, "")
    kids = [mathml_to_text(k) for k in node]
    if tag in ("mi", "mn", "mo", "mtext", "ms"):
        return (node.text or "").strip()
    if tag == "msub" and len(kids) == 2:
        return f"{kids[0]}_{kids[1]}"
    if tag == "msup" and len(kids) == 2:
        return f"{kids[0]}^{kids[1]}"
    if tag == "msubsup" and len(kids) == 3:
        return f"{kids[0]}_{kids[1]}^{kids[2]}"
    if tag == "mfrac" and len(kids) == 2:
        return f"({kids[0]})/({kids[1]})"
    if tag == "msqrt":
        return f"sqrt({' '.join(kids)})"
    if tag == "mroot" and len(kids) == 2:
        return f"root{kids[1]}({kids[0]})"
    if tag in ("munder", "mover", "munderover"):
        return " ".join(kids)
    if tag == "annotation" or tag == "annotation-xml":
        return ""
    return " ".join(k for k in kids if k)


def cnxml_text(node: ET.Element) -> str:
    """Text of a CNXML element, with formulas linearized and figures,
    images and cross-reference links dropped."""
    parts: list[str] = []

    def walk(el: ET.Element) -> None:
        tag = el.tag
        if tag == MATHML + "math":
            formula = re.sub(r"\s+", " ", mathml_to_text(el)).strip()
            parts.append(f" {formula} ")
        elif tag in (CNXML + "media", CNXML + "image"):
            pass
        elif tag == CNXML + "row":
            # One line per table row, cells separated by " | ".
            cells = [re.sub(r"\s+", " ", cnxml_text(entry)).strip()
                     for entry in el]
            parts.append("\n" + " | ".join(cells) + "\n")
        else:
            local = tag.replace(CNXML, "")
            if local in ("para", "title", "item", "caption", "equation",
                         "problem", "solution", "note", "list", "table"):
                parts.append("\n")
                if local == "item":
                    parts.append("- ")
            if el.text:
                parts.append(el.text)
            for child in el:
                walk(child)
            if local in ("para", "title", "caption", "equation"):
                parts.append("\n")
        if el.tail:
            parts.append(el.tail)

    walk(node)
    text = "".join(parts)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def openstax(downloads: Path, out: JsonlWriter) -> None:
    for url in OPENSTAX_REPOS:
        repo = downloads / Path(url).stem
        if not repo.exists():
            log(f"cloning {url} (text only, no images)")
            subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none",
                            "--sparse", url, str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "sparse-checkout", "set",
                            "collections", "modules"], check=True)
        for collection in sorted((repo / "collections").glob("*.xml")):
            if collection.name.removesuffix(".collection.xml") in OPENSTAX_SKIP:
                log(f"  skipping {collection.stem}: near-copy of another book")
                continue
            tree = ET.parse(collection)
            ns = {"md": "http://cnx.rice.edu/mdml",
                  "col": "http://cnx.rice.edu/collxml"}
            book = tree.findtext(".//md:title", namespaces=ns) or collection.stem
            license_ = tree.findtext(".//md:license", namespaces=ns) or "?"
            modules = [m.get("document")
                       for m in tree.iter("{http://cnx.rice.edu/collxml}module")]
            log(f"  {book}: {len(modules)} sections ({license_})")
            for module in modules:
                path = repo / "modules" / module / "index.cnxml"
                if not path.exists():
                    continue
                doc = ET.parse(path).getroot()
                title = doc.findtext(CNXML + "title") or ""
                content = doc.find(CNXML + "content")
                if content is None:
                    continue
                text = cnxml_text(content)
                if len(text) < 500:
                    continue
                out.add(f"{collection.stem}/{module}", f"{book}: {title}",
                        f"{title}\n\n{text}")


def hf_download(repo: str, patterns: list[str], folder: str) -> None:
    """Fetches the matching files of a Hugging Face dataset into
    OUT/folder, in parallel; finished files are skipped, interrupted ones
    resume."""
    from huggingface_hub import snapshot_download

    target = OUT / folder
    log(f"{repo}: {', '.join(patterns)} -> {target}")
    snapshot_download(repo_id=repo, repo_type="dataset",
                      allow_patterns=patterns, local_dir=target,
                      max_workers=8)
    log(f"  {target}: {size_on_disk(target)}")


def cmd_wikipedia(args) -> None:
    hf_download(*WIKIPEDIA)


def cmd_stackexchange(args) -> None:
    hf_download(*STACKEXCHANGE)


def cmd_fineweb(args) -> None:
    n = max(1, min(args.shards, FINEWEB_SHARDS))
    hf_download(FINEWEB, [f"sample/10BT/{i:03d}_00000.parquet" for i in range(n)],
                "fineweb-edu")


def cmd_textbooks(args) -> None:
    path = OUT / "textbooks.jsonl"
    if path.exists() and not args.force:
        log(f"{path} exists (--force to convert again)")
        return
    sources = OUT / "sources"
    writer = JsonlWriter(path, "textbooks")
    failed = []
    for name, convert in [("Lessons in Electric Circuits", lessons_in_electric_circuits),
                          ("OpenStax physics", openstax)]:
        log(f"{name} ...")
        try:
            convert(sources, writer)
        except BaseException as error:
            failed.append(name)
            log(f"  {name} FAILED: {error!r}")
    writer.close()
    if failed:
        # Leave no file, so the next run tries again.
        path.unlink()
        sys.exit(f"textbooks incomplete ({', '.join(failed)} failed); run again")


def cmd_manuals(args) -> None:
    folder = Path(args.folder).expanduser()
    writer = JsonlWriter(OUT / "manuals.jsonl", "manuals")
    for path in sorted(folder.rglob("*")):
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                from pypdf import PdfReader

                text = "\n\n".join(page.extract_text() or ""
                                   for page in PdfReader(path).pages)
            elif suffix in (".txt", ".md"):
                text = path.read_text(encoding="utf-8", errors="replace")
            elif suffix in (".html", ".htm"):
                text = html_to_text(path.read_bytes())
            else:
                continue
        except Exception as error:
            log(f"  skipped {path}: {error!r}")
            continue
        if len(text.strip()) >= 200:
            writer.add(str(path.relative_to(folder)), path.stem, text)
    writer.close()
    log("Manuals stay under data/, which git ignores. Never commit them.")


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=str(OUT),
                        help=f"download folder (default {OUT})")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("wikipedia", help="all of English Wikipedia, 11.6 GB")
    p = sub.add_parser("fineweb", help="FineWeb-Edu shards, 2.15 GB each")
    p.add_argument("--shards", type=int, default=3,
                   help=f"how many of the {FINEWEB_SHARDS} shards (default 3)")
    sub.add_parser("stackexchange", help="Electronics Stack Exchange, 1.0 GB")
    p = sub.add_parser("textbooks", help="LEC and OpenStax, to textbooks.jsonl")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("manuals", help="your own manuals (never committed)")
    p.add_argument("folder")
    p = sub.add_parser("all", help="every public source")
    p.add_argument("--shards", type=int, default=3)

    args = parser.parse_args()
    OUT = Path(args.out)
    commands = {
        "textbooks": cmd_textbooks,
        "stackexchange": cmd_stackexchange,
        "wikipedia": cmd_wikipedia,
        "fineweb": cmd_fineweb,
        "manuals": cmd_manuals,
    }
    if args.command != "all":
        commands[args.command](args)
        return
    args.force = False
    failed = []
    for name in ["textbooks", "stackexchange", "wikipedia", "fineweb"]:
        log(f"\n=== {name} ===")
        try:
            commands[name](args)
        except Exception as error:  # one failing source must not stop the rest
            failed.append(name)
            log(f"{name} FAILED: {error!r}; run it again on its own later")
    log(f"\n{OUT}: {size_on_disk(OUT)} on disk")
    if failed:
        log(f"failed: {', '.join(failed)}")
    log("next: cargo run --release --example build_corpus")


if __name__ == "__main__":
    main()
