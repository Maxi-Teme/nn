# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "beautifulsoup4>=4.12",
#     "lxml>=5",
#     "datasets>=3",
#     "py7zr>=0.22",
#     "pypdf>=5",
#     "requests>=2.31",
# ]
# ///
"""Builds the physics and electronics pretraining corpus for `pretrain`.

Run it on your own machine (it downloads several GB), from the repository
root, with uv (https://docs.astral.sh/uv/), which installs the dependencies
listed above on first use:

    uv run scripts/electronics_corpus.py all          # every public source
    uv run scripts/electronics_corpus.py manuals ~/manuals   # optional
    uv run scripts/electronics_corpus.py build        # clean, dedupe, split

Every source step writes `data/corpus/electronics/raw/<source>.jsonl` (one
JSON document per line: id, source, title, text) and is skipped when that
file exists, so an interrupted `all` continues where it stopped; delete a
file (or pass --force) to fetch that source again. `build` then cleans and
deduplicates all of them and writes `train.txt` and `val.txt`, documents
separated by a line `<|endoftext|>`, which the `tokenize_corpus` example
turns into tokens.

Sources:

- textbooks: Lessons in Electric Circuits (Kuphaldt, Design Science
  License), OpenStax University Physics and College Physics (Creative
  Commons, see the license line each book reports), Wikibooks electronics
  books (CC BY-SA)
- stackexchange: the Electronics Stack Exchange dump (CC BY-SA), each
  question followed by its best answers
- wikipedia: English Wikipedia articles about physics, electronics and
  electrical engineering (keyword filter), plus a random general slice
- fineweb: FineWeb-Edu (educational web pages) with the same keyword filter
- manuals: your own folder of manuals (.pdf, .txt, .md, .html). The output
  stays under data/, which git ignores. Never commit it.

`data/` is in .gitignore, so nothing this script writes can be committed by
accident.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator

OUT = Path("data/corpus/electronics")
END_OF_TEXT = "<|endoftext|>"
USER_AGENT = "nn-corpus-builder/0.1 (personal research; python-requests)"

LEC_URL = "https://ibiblio.org/kuphaldt/electricCircuits/liechtml.tar.gz"
OPENSTAX_REPOS = [
    "https://github.com/openstax/osbooks-university-physics-bundle.git",
    "https://github.com/openstax/osbooks-college-physics-bundle.git",
]
WIKIBOOKS_API = "https://en.wikibooks.org/w/api.php"
# Book prefixes on Wikibooks; every page whose title starts with one is taken.
WIKIBOOKS_BOOKS = [
    "Electronics",
    "Circuit Theory",
    "Electronics Handbook",
    "Practical Electronics",
    "Electrical Wiring",
    "Semiconductor Electronics",
    "Analog and Digital Conversion",
    "Electric Circuits",
    "Physics Study Guide",
]
SE_DUMP_URL = (
    "https://archive.org/download/stackexchange_20251231/"
    "stackexchange_20251231/electronics.stackexchange.com.7z"
)
WIKIPEDIA = ("wikimedia/wikipedia", "20231101.en")
FINEWEB = ("HuggingFaceFW/fineweb-edu", "sample-10BT")

# ---------------------------------------------------------------------------
# Topic filter

# Words that mark a text as being about electricity and electronics. Each
# counts double.
ELECTRICAL = """
voltage volts volt current amps ampere amperes ammeter resistor resistors
resistance ohm ohms capacitor capacitors capacitance inductor inductors
inductance transistor transistors mosfet bjt diode diodes led leds
semiconductor semiconductors circuit circuits schematic breadboard pcb
solder soldering multimeter oscilloscope wattage watt watts kilowatt kwh
transformer transformers rectifier inverter relay relays fuse fuses breaker
breakers rcd gfci gfi afci wiring wire wires cable conductor conductors
insulation earthing grounding grounded neutral mains outlet outlets socket
sockets plug switchgear electrician electrical electric electricity
electronics electronic amplifier op-amp opamp oscillator microcontroller
arduino voltmeter impedance reactance kirchhoff ohm's alternating
direct-current ac dc battery batteries charger charging electrode
electrolytic potentiometer thermistor photodiode solenoid motor motors
generator alternator dynamo coil coils winding windings ferrite
electromagnetic electromagnet magnetic induction emf
""".split()
# Broader physics and engineering words. Each counts once.
PHYSICS = """
physics physical energy force forces momentum velocity acceleration mass
newton joule joules kelvin thermodynamics thermodynamic entropy heat
temperature pressure wave waves frequency wavelength oscillation
resonance optics photon photons electron electrons proton neutron atom
atoms atomic nucleus quantum relativity gravitational gravity field fields
charge charges coulomb electrostatic potential kinetic friction torque
engineering engineer engineers signal signals sensor sensors heater
appliance appliances thermostat power efficiency
""".split()
_WORD = re.compile(r"[a-z][a-z'\-]*")
_ELECTRICAL = set(ELECTRICAL)
_PHYSICS = set(PHYSICS)


def topic_score(text: str, max_chars: int = 6000) -> tuple[float, int]:
    """Keyword hits per 100 words (electrical words count double) and the
    number of distinct keywords, over the first `max_chars` characters."""
    words = _WORD.findall(text[:max_chars].lower())
    if not words:
        return 0.0, 0
    hits = 0
    distinct = set()
    for word in words:
        if word in _ELECTRICAL:
            hits += 2
            distinct.add(word)
        elif word in _PHYSICS:
            hits += 1
            distinct.add(word)
    return 100.0 * hits / len(words), len(distinct)


def on_topic(text: str, min_score: float, min_distinct: int = 5) -> bool:
    score, distinct = topic_score(text)
    return score >= min_score and distinct >= min_distinct


# ---------------------------------------------------------------------------
# Helpers


def log(message: str) -> None:
    print(message, flush=True)


def raw_path(source: str) -> Path:
    return OUT / "raw" / f"{source}.jsonl"


class RawWriter:
    """Writes documents of one source to `raw/<source>.jsonl`, through a
    temporary file, so an interrupted step leaves nothing behind."""

    def __init__(self, source: str):
        self.path = raw_path(source)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path.with_suffix(".jsonl.tmp")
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


def done_already(sources: Iterable[str], force: bool) -> bool:
    existing = [s for s in sources if raw_path(s).exists()]
    if existing and not force:
        log(f"skipping {', '.join(existing)}: already in {OUT / 'raw'} "
            "(--force to redo)")
        return len(existing) == len(list(sources))
    return False


def download(url: str, dest: Path) -> Path:
    """Downloads `url` to `dest` unless it is there, with progress."""
    import requests

    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"downloading {url}")
    with requests.get(url, stream=True, timeout=60,
                      headers={"User-Agent": USER_AGENT}) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        done = 0
        with tmp.open("wb") as f:
            for chunk in response.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB",
                          end="", flush=True)
    print()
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


def lessons_in_electric_circuits(downloads: Path, out: RawWriter) -> None:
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


def openstax(downloads: Path, out: RawWriter) -> None:
    for url in OPENSTAX_REPOS:
        repo = downloads / Path(url).stem
        if not repo.exists():
            log(f"cloning {url} (text only, no images)")
            subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none",
                            "--sparse", url, str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "sparse-checkout", "set",
                            "collections", "modules"], check=True)
        for collection in sorted((repo / "collections").glob("*.xml")):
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


def wikibooks(out: RawWriter) -> None:
    import requests

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    def api(**params):
        params |= {"action": "query", "format": "json", "formatversion": "2"}
        for attempt in range(5):
            response = session.get(WIKIBOOKS_API, params=params, timeout=60)
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            response.raise_for_status()
            return response.json()
        response.raise_for_status()

    for book in WIKIBOOKS_BOOKS:
        titles: list[str] = []
        cont: dict = {}
        while True:
            data = api(list="allpages", apprefix=book, aplimit="500",
                       apfilterredir="nonredirects", **cont)
            titles += [p["title"] for p in data["query"]["allpages"]
                       if p["title"] == book or p["title"].startswith(book + "/")]
            if "continue" not in data:
                break
            cont = {"apcontinue": data["continue"]["apcontinue"]}
        log(f"  Wikibooks {book}: {len(titles)} pages")
        for title in titles:
            data = api(prop="extracts", explaintext="1", titles=title)
            page = data["query"]["pages"][0]
            text = page.get("extract") or ""
            if len(text) >= 500:
                out.add(title, title, f"{title}\n\n{text}")
            time.sleep(0.1)


def cmd_textbooks(args) -> None:
    downloads = OUT / "downloads"
    steps = [
        ("lessons_in_electric_circuits",
         lambda w: lessons_in_electric_circuits(downloads, w)),
        ("openstax_physics", lambda w: openstax(downloads, w)),
        ("wikibooks", wikibooks),
    ]
    for source, run in steps:
        if raw_path(source).exists() and not args.force:
            log(f"skipping {source}: {raw_path(source)} exists")
            continue
        log(f"{source} ...")
        writer = RawWriter(source)
        try:
            run(writer)
        except Exception as error:  # one unreachable site must not stop the rest
            writer.file.close()
            writer.tmp.unlink(missing_ok=True)
            log(f"  FAILED: {error!r}; the other sources continue")
            continue
        writer.close()


# ---------------------------------------------------------------------------
# Stack Exchange


def iter_posts(posts_xml: Path) -> Iterator[dict]:
    for _, el in ET.iterparse(posts_xml, events=("end",)):
        if el.tag == "row":
            yield dict(el.attrib)
        el.clear()


def cmd_stackexchange(args) -> None:
    if done_already(["stackexchange"], args.force):
        return
    import py7zr

    downloads = OUT / "downloads"
    dump = Path(args.dump) if args.dump else download(
        args.url, downloads / "electronics.stackexchange.com.7z")
    posts_xml = downloads / "electronics-se" / "Posts.xml"
    if not posts_xml.exists():
        log(f"extracting Posts.xml from {dump}")
        with py7zr.SevenZipFile(dump) as archive:
            archive.extract(path=posts_xml.parent, targets=["Posts.xml"])

    # Pass 1: questions; pass 2: answers. Keeps only what is needed.
    questions: dict[str, dict] = {}
    for row in iter_posts(posts_xml):
        if row.get("PostTypeId") == "1" and int(row.get("Score", 0)) >= args.min_question_score:
            questions[row["Id"]] = {
                "title": row.get("Title", ""),
                "body": row.get("Body", ""),
                "accepted": row.get("AcceptedAnswerId"),
                "tags": row.get("Tags", ""),
            }
    log(f"{len(questions)} questions with score >= {args.min_question_score}")
    answers: dict[str, list[tuple[int, bool, str]]] = defaultdict(list)
    for row in iter_posts(posts_xml):
        if row.get("PostTypeId") != "2":
            continue
        question = questions.get(row.get("ParentId", ""))
        score = int(row.get("Score", 0))
        if question is None or score < args.min_answer_score:
            continue
        accepted = question["accepted"] == row["Id"]
        answers[row["ParentId"]].append((score, accepted, row.get("Body", "")))

    writer = RawWriter("stackexchange")
    for qid, question in questions.items():
        best = sorted(answers.get(qid, []), key=lambda a: (a[1], a[0]),
                      reverse=True)[: args.max_answers]
        if not best:
            continue
        parts = [f"Question: {question['title']}",
                 html_to_text(question["body"])]
        for score, accepted, body in best:
            parts.append("Answer:")
            parts.append(html_to_text(body))
        writer.add(qid, question["title"], "\n\n".join(parts))
    writer.close()
    if not args.keep_xml:
        posts_xml.unlink()


# ---------------------------------------------------------------------------
# Wikipedia and FineWeb-Edu


def stable_fraction(key: str) -> float:
    """A number in [0, 1) that depends only on `key`: deterministic
    sampling and splitting."""
    digest = hashlib.blake2b(key.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") / 2**64


def stream(name: str, config: str):
    from datasets import load_dataset

    return load_dataset(name, config, split="train", streaming=True)


def cmd_wikipedia(args) -> None:
    if done_already(["wikipedia_topic", "wikipedia_general"], args.force):
        return
    topic = RawWriter("wikipedia_topic")
    general = RawWriter("wikipedia_general")
    topic_cap, general_cap = args.topic_mb * 1e6, args.general_mb * 1e6
    # Roughly 20 GB of article text: sample a slice of it for the general
    # part, spread over the whole dump.
    general_rate = min(1.0, 2 * args.general_mb / 20_000)
    start = time.time()
    for i, article in enumerate(stream(*WIKIPEDIA)):
        text = article["text"]
        if len(text) < 1000:
            continue
        if topic.chars < topic_cap and on_topic(text, args.min_score):
            topic.add(article["id"], article["title"],
                      f"{article['title']}\n\n{text}")
        elif (general.chars < general_cap
              and stable_fraction(article["id"]) < general_rate):
            general.add(article["id"], article["title"],
                        f"{article['title']}\n\n{text}")
        if i % 20_000 == 0:
            log(f"  {i} articles, {time.time() - start:.0f} s: topic "
                f"{topic.chars / 1e6:.0f} MB ({topic.docs} articles), general "
                f"{general.chars / 1e6:.0f} MB")
        if (args.max_articles and i >= args.max_articles) or (
                topic.chars >= topic_cap and general.chars >= general_cap):
            break
    topic.close()
    general.close()


def cmd_fineweb(args) -> None:
    if done_already(["fineweb_edu"], args.force):
        return
    writer = RawWriter("fineweb_edu")
    cap, scan_cap = args.mb * 1e6, args.scan_gb * 1e9
    scanned = 0
    start = time.time()
    for i, row in enumerate(stream(*FINEWEB)):
        text = row["text"]
        scanned += len(text)
        if (row.get("int_score") or 0) >= args.min_edu_score and on_topic(
                text, args.min_score):
            writer.add(row["id"], row.get("url") or "", text)
        if i % 50_000 == 0:
            rate = 100 * writer.chars / max(scanned, 1)
            log(f"  scanned {scanned / 1e9:.2f} GB in "
                f"{time.time() - start:.0f} s, kept {writer.chars / 1e6:.0f} MB "
                f"({rate:.1f} %)")
        if writer.chars >= cap or scanned >= scan_cap:
            break
    writer.close()


# ---------------------------------------------------------------------------
# Your own manuals


def cmd_manuals(args) -> None:
    folder = Path(args.folder).expanduser()
    writer = RawWriter("manuals")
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


# ---------------------------------------------------------------------------
# Build: clean, deduplicate, split


_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\ufeff]")


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text).replace(END_OF_TEXT, "")
    text = re.sub(r"[ \t\u00a0]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fingerprint(text: str) -> bytes:
    normal = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.blake2b(normal.encode(), digest_size=12).digest()


def cmd_build(args) -> None:
    sources = sorted((OUT / "raw").glob("*.jsonl"))
    if not sources:
        sys.exit(f"nothing in {OUT / 'raw'}; run the source steps first")
    seen_docs: set[bytes] = set()
    seen_paragraphs: set[bytes] = set()
    stats: dict[str, dict] = {}
    train = (OUT / "train.txt").open("w", encoding="utf-8")
    val = (OUT / "val.txt").open("w", encoding="utf-8")
    for path in sources:
        source = path.stem
        s = stats[source] = defaultdict(int)
        with path.open(encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                s["documents_in"] += 1
                text = clean(doc["text"])
                key = fingerprint(text)
                if key in seen_docs:
                    s["duplicate_documents"] += 1
                    continue
                seen_docs.add(key)
                # Drop long paragraphs seen before: boilerplate, quotes,
                # copies of the same article in another source.
                paragraphs = []
                for paragraph in text.split("\n\n"):
                    if len(paragraph) >= 200:
                        p_key = fingerprint(paragraph)
                        if p_key in seen_paragraphs:
                            s["duplicate_paragraphs"] += 1
                            continue
                        seen_paragraphs.add(p_key)
                    paragraphs.append(paragraph)
                text = "\n\n".join(paragraphs).strip()
                if len(text) < args.min_chars:
                    s["too_short"] += 1
                    continue
                split = "val" if stable_fraction(doc["id"]) < args.val_fraction else "train"
                (val if split == "val" else train).write(
                    f"{text}\n{END_OF_TEXT}\n")
                s[f"{split}_documents"] += 1
                s[f"{split}_bytes"] += len(text.encode()) + 1
    train.close()
    val.close()

    # About 4 bytes of English per BPE token; tokenize_corpus gives the
    # exact count.
    total = sum(s["train_bytes"] for s in stats.values()) or 1
    log(f"\n{'source':28} {'docs':>9} {'train MB':>9} {'~M tokens':>10} "
        f"{'share':>6} {'val docs':>9} {'dupes':>7}")
    for source, s in stats.items():
        log(f"{source:28} {s['train_documents']:9d} "
            f"{s['train_bytes'] / 1e6:9.1f} {s['train_bytes'] / 4e6:10.1f} "
            f"{100 * s['train_bytes'] / total:5.1f}% {s['val_documents']:9d} "
            f"{s['duplicate_documents']:7d}")
    log(f"{'total':28} {sum(s['train_documents'] for s in stats.values()):9d} "
        f"{total / 1e6:9.1f} {total / 4e6:10.1f}")
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    log(f"\nwrote {OUT / 'train.txt'}, {OUT / 'val.txt'}, {OUT / 'stats.json'}")
    log("next: cargo run --release --example tokenize_corpus")


# ---------------------------------------------------------------------------


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=str(OUT),
                        help=f"corpus folder (default {OUT})")
    parser.add_argument("--force", action="store_true",
                        help="fetch sources again even if their file exists")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("textbooks", help="LEC, OpenStax physics, Wikibooks")

    p = sub.add_parser("stackexchange", help="Electronics Stack Exchange")
    p.add_argument("--dump", help="an already downloaded .7z dump")
    p.add_argument("--url", default=SE_DUMP_URL)
    p.add_argument("--min-question-score", type=int, default=1)
    p.add_argument("--min-answer-score", type=int, default=1)
    p.add_argument("--max-answers", type=int, default=3)
    p.add_argument("--keep-xml", action="store_true",
                   help="keep the extracted Posts.xml (several GB)")

    p = sub.add_parser("wikipedia", help="topic and general Wikipedia slices")
    p.add_argument("--topic-mb", type=float, default=400)
    p.add_argument("--general-mb", type=float, default=100)
    p.add_argument("--min-score", type=float, default=4.0,
                   help="keyword hits per 100 words to count as on topic")
    p.add_argument("--max-articles", type=int, default=0,
                   help="stop after this many articles (0: all)")

    p = sub.add_parser("fineweb", help="FineWeb-Edu, keyword filtered")
    p.add_argument("--mb", type=float, default=500, help="text to keep")
    p.add_argument("--scan-gb", type=float, default=30,
                   help="stop after reading this much text")
    p.add_argument("--min-score", type=float, default=5.0)
    p.add_argument("--min-edu-score", type=int, default=3)

    p = sub.add_parser("manuals", help="your own manuals (never committed)")
    p.add_argument("folder")

    p = sub.add_parser("build", help="clean, dedupe, split into train/val")
    p.add_argument("--val-fraction", type=float, default=0.005)
    p.add_argument("--min-chars", type=int, default=300)

    sub.add_parser("all", help="every public source, then build")

    args = parser.parse_args()
    OUT = Path(args.out)
    commands = {
        "textbooks": cmd_textbooks,
        "stackexchange": cmd_stackexchange,
        "wikipedia": cmd_wikipedia,
        "fineweb": cmd_fineweb,
        "manuals": cmd_manuals,
        "build": cmd_build,
    }
    if args.command == "all":
        # Defaults of every step; a failing source does not stop the others.
        failed = []
        for name in ["textbooks", "stackexchange", "wikipedia", "fineweb",
                     "build"]:
            log(f"\n=== {name} ===")
            step_args = parser.parse_args(
                ["--out", str(OUT)] + (["--force"] if args.force else [])
                + [name])
            try:
                commands[name](step_args)
            except Exception as error:
                failed.append(name)
                log(f"{name} FAILED: {error!r}; continuing with the rest")
        if failed:
            log(f"\nfailed: {', '.join(failed)}. Run them again on their own "
                "(e.g. `uv run scripts/electronics_corpus.py stackexchange "
                "--dump FILE.7z`), then `build`.")
    else:
        commands[args.command](args)


if __name__ == "__main__":
    main()
