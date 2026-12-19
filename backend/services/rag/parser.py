"""PDF -> sections. Headings come from font size / bold flags plus numbering and known names."""
import re
from collections import Counter
from dataclasses import dataclass

import pymupdf as fitz  # PyMuPDF

CANONICAL = [
    ("references", r"^(references|bibliography|acknowledg)"),
    ("appendix", r"^appendix|^supplementary"),
    ("abstract", r"abstract"),
    ("introduction", r"introduction"),
    ("related_work", r"related work|background|prior work|literature"),
    ("method", r"method|approach|model|architecture|framework|algorithm|proposed|system"),
    ("experiments", r"experiment|evaluation|setup|setting|implementation|dataset|training"),
    ("results", r"result|analysis|ablation|findings|performance"),
    ("discussion", r"discussion|limitation"),
    ("conclusion", r"conclusion|future work|summary|concluding"),
]
NUMBERING = r"(?:\d+(?:\.\d+)*\.?|[IVX]+\.|[A-Z]\.)"
NUMBERED_HEADING = re.compile(rf"^{NUMBERING}\s+[A-Z][^.!?]{{2,80}}$")
NUMBER_ONLY = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[A-Z](?:\.\d+)*)$")
DEPTH = re.compile(r"^(\d+(?:\.\d+)*|[A-Z](?:\.\d+)*)\.?\s")
ARXIV_STAMP = re.compile(r"^arXiv:", re.I)

# Case-sensitive on purpose: a wrapped body line that is just "method" must not become a heading.
_NAMES = ["abstract", "introduction", "related work", "background", "method", "methods", "methodology", "approach",
          "experiment", "experiments", "result", "results", "discussion", "conclusion", "conclusions", "references",
          "acknowledgments", "acknowledgements", "appendix"]
_FORMS = sorted({f for n in _NAMES for f in (n.capitalize(), n.title(), n.upper())}, key=len, reverse=True)
KNOWN_HEADING = re.compile(rf"^(?:{NUMBERING}\s+)?(?:{'|'.join(map(re.escape, _FORMS))})(?:\s.*)?$")


@dataclass
class Section:
    title: str
    kind: str          # canonical type
    text: str
    page: int


@dataclass
class ParsedPaper:
    title: str
    sections: list[Section]


def classify(title: str) -> str:
    t = title.lower()
    for kind, pattern in CANONICAL:      # the first matching canonical type wins, in priority order
        if re.search(pattern, t):
            return kind
    return "other"


LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"})


def _words_in(words, bbox):
    """Words whose centre lies inside the line box, left to right. Word-level extraction infers spaces
    that span-level text lacks (the 'dict' output of some LaTeX PDFs reads 'Weuseabatchsizeof32')."""
    x0, y0, x1, y1 = bbox
    inside = [w for w in words if x0 - 1 <= (w[0] + w[2]) / 2 <= x1 + 1 and y0 - 1 <= (w[1] + w[3]) / 2 <= y1 + 1]
    return " ".join(w[4] for w in sorted(inside, key=lambda w: w[0]))


def _lines(doc):
    """Yield (page, text, size, bold) for each text line, in reading order."""
    for pno, page in enumerate(doc, start=1):
        words = page.get_text("words")
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = (_words_in(words, line["bbox"]) or "".join(s["text"] for s in spans)).strip()
                text = text.translate(LIGATURES)
                size = max(s["size"] for s in spans)
                bold = all(bool(s["flags"] & 16) or any(k in s["font"].lower() for k in ("bold", "medi", "black"))
                           for s in spans)
                yield pno, text, size, bold


def _merge_numbers(lines):
    """LaTeX PDFs often put the section number and its title on separate lines ("3", "Model Architecture")."""
    out, i = [], 0
    while i < len(lines):
        pno, text, size, bold = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        if (nxt and bold and NUMBER_ONLY.match(text) and nxt[0] == pno and nxt[3] and abs(nxt[2] - size) < 0.6
                and len(nxt[1]) < 90):
            out.append((pno, f"{text} {nxt[1]}", size, bold))
            i += 2
        else:
            out.append(lines[i])
            i += 1
    return out


def _title(first_page) -> str:
    cands = [l for l in first_page if not ARXIV_STAMP.match(l[1])]
    if not cands:
        return "Untitled"
    top = max(l[2] for l in cands)
    return " ".join(l[1] for l in cands if abs(l[2] - top) < 0.5).strip() or "Untitled"


def parse_pdf(data: bytes) -> ParsedPaper:
    doc = fitz.open(stream=data, filetype="pdf")
    lines = _merge_numbers(list(_lines(doc)))
    if not lines:
        return ParsedPaper(title="Untitled", sections=[])

    sizes = Counter()
    for _, text, size, _ in lines:
        sizes[round(size, 1)] += len(text)
    body_size = sizes.most_common(1)[0][0]

    first_page = [l for l in lines if l[0] == 1]
    title = _title(first_page)
    title_lines = set(title.split())

    def is_heading(text, size, bold):
        if len(text) > 90:
            return False
        styled = bold or size > body_size + 0.5
        numbered = bool(NUMBERED_HEADING.match(text))
        known = bool(KNOWN_HEADING.match(text))
        return (styled and (numbered or known)) or (known and numbered)

    raw: list[tuple[str, int, str, int]] = []      # (title, depth, text, page)
    cur_title, cur_depth, cur_page, buf = "Front matter", 1, 1, []

    def flush():
        text = _clean("\n".join(buf))
        # keep empty headings ("3 Deep Residual Learning" followed at once by "3.1 ..."): subsections inherit their type
        if text or cur_title != "Front matter":
            raw.append((cur_title, cur_depth, text, cur_page))

    for pno, text, size, bold in lines:
        if pno == 1 and ARXIV_STAMP.match(text):
            continue
        if pno == 1 and set(text.split()) <= title_lines and size > body_size + 0.5:
            continue                                   # the title itself
        if is_heading(text, size, bold):
            flush()
            m = DEPTH.match(text)
            cur_depth = m.group(1).count(".") + 1 if m else 1
            cur_title = re.sub(rf"^{NUMBERING}\s+", "", text).strip()
            cur_page, buf = pno, []
        else:
            buf.append(text)
    flush()

    sections = _assign_kinds(raw)
    sections = [s for s in sections if s.kind != "references" and s.text]
    if not sections:  # no headings recognised: single body section
        sections = [Section("Body", "body", _clean("\n".join(l[1] for l in lines)), 1)]
    return ParsedPaper(title=title, sections=sections)


def _assign_kinds(raw) -> list[Section]:
    """Canonical type per section. Subsections inherit their top-level section's type; an unrecognised
    top-level section between the introduction/related work and the experiments is part of the method."""
    out: list[Section] = []
    parent_kind, seen_early, seen_late, seen_refs = "other", False, False, False
    for title, depth, text, page in raw:
        if title == "Front matter":
            kind = "front"
        elif depth >= 2:
            kind = parent_kind
        else:
            kind = classify(title)
            if seen_refs and kind != "references":
                kind = "appendix"                      # whatever follows the references is appendix material
            elif kind == "other" and seen_early and not seen_late:
                kind = "method"
            seen_refs |= kind == "references"
            parent_kind = kind
            seen_early |= kind in ("introduction", "related_work", "abstract")
            seen_late |= kind in ("experiments", "results", "conclusion", "discussion")
        out.append(Section(title, kind, text, page))
    return out


def _clean(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # de-hyphenate line breaks
    text = re.sub(r"(?<![.!?:\n])\n(?!\n)", " ", text)     # join wrapped lines
    return re.sub(r"[ \t]+", " ", text).strip()
