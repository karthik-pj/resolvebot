"""
policy_search.py - the RAG part (PDF §2.4).

1. Read policies.md and split it into documents at every "# " title line.
2. Read each document's doc_id from its "**Document ID:**" line and match it
   to manifest.json (status + effective_date).
3. Drop superseded documents completely. Documents that start AFTER APP_TODAY
   are kept but flagged in_effect=False, so the assistant can mention them as
   a future change (with their start date) but never apply them.
4. Split each document into chunks at "### §x.y" headings -> one chunk per
   numbered section, so every search hit has a doc_id + section to cite.
5. Rank chunks with BM25 (classic keyword search, ~40 lines, no downloads,
   runs on any CPU). Return only the top few chunks - never the whole file.
"""
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date

from app.rules import fmt_date

DOC_ID_RE = re.compile(r"\*\*Document ID:\*\*\s*([A-Za-z0-9_\-]+)")
SECTION_RE = re.compile(r"(§\d+(?:\.\d+)*)\s*(.*)")

# Very common words carry no meaning for search.
STOPWORDS = set("""
a an the and or of to in on for is are was be been it its this that these those i me my we our you
your can could do does did how what when where which who why will would should with from at by as
if not no so than then there their they them about into any all some have has had am please shopsphere
""".split())


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in STOPWORDS:
            continue
        # tiny "stemmer": returns -> return, days -> day (but keep 'ss' words)
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


@dataclass
class Chunk:
    doc_id: str
    title: str
    doc_type: str          # policy | faq
    effective_date: date
    section: str           # "§2.1"
    heading: str           # "Standard return window"
    parent_heading: str    # "§2 Return window"
    text: str


class PolicyIndex:
    def __init__(self, policies_path: str, manifest_path: str, today: date):
        self.today = today
        with open(manifest_path, encoding="utf-8") as f:
            manifest = {m["doc_id"]: m for m in json.load(f)}
        with open(policies_path, encoding="utf-8") as f:
            raw = f.read()

        self.chunks: list[Chunk] = []
        for doc_text in self._split_documents(raw):
            m = DOC_ID_RE.search(doc_text)
            if not m:
                continue
            doc_id = m.group(1)
            meta = manifest.get(doc_id)
            if meta is None:
                continue                                  # unknown doc -> ignore
            if meta.get("status") != "current":
                continue                                  # superseded -> NEVER use
            eff = date.fromisoformat(meta["effective_date"])
            self.chunks.extend(self._split_sections(doc_text, doc_id, meta, eff))

        # ---- BM25 pre-computation ----
        self.docs_tokens = [tokenize(self._index_text(c)) for c in self.chunks]
        self.doc_len = [len(t) for t in self.docs_tokens]
        self.avg_len = sum(self.doc_len) / max(len(self.doc_len), 1)
        self.tf = [Counter(t) for t in self.docs_tokens]
        df = Counter()
        for toks in self.docs_tokens:
            df.update(set(toks))
        n = len(self.chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    # ---------------- parsing ----------------
    @staticmethod
    def _split_documents(raw: str) -> list[str]:
        docs, current = [], []
        for line in raw.splitlines():
            if line.startswith("# ") and current:     # new "# Title" = new document
                docs.append("\n".join(current))
                current = []
            current.append(line)
        if current:
            docs.append("\n".join(current))
        return docs

    @staticmethod
    def _split_sections(doc_text, doc_id, meta, eff) -> list[Chunk]:
        chunks, parent, cur = [], "", None
        for line in doc_text.splitlines():
            if line.startswith("### "):
                if cur:
                    chunks.append(cur)
                sm = SECTION_RE.search(line[4:])
                section, heading = (sm.group(1), sm.group(2).strip()) if sm else ("", line[4:].strip())
                cur = Chunk(doc_id, meta["title"], meta.get("doc_type", "policy"), eff,
                            section, heading, parent, "")
            elif line.startswith("## "):
                if cur:
                    chunks.append(cur)
                    cur = None
                parent = line[3:].strip()
            elif cur is not None:
                cur.text += line + "\n"
        if cur:
            chunks.append(cur)
        for c in chunks:
            c.text = c.text.strip()
        return chunks

    @staticmethod
    def _index_text(c: Chunk) -> str:
        # Headings are included so "warranty laptop" finds "§2.2 Laptops".
        return f"{c.title} {c.parent_heading} {c.heading} {c.text}"

    # ---------------- search ----------------
    def _bm25(self, q_tokens, i, k1=1.5, b=0.75) -> float:
        score, tf, dl = 0.0, self.tf[i], self.doc_len[i]
        for w in q_tokens:
            if w not in tf:
                continue
            f = tf[w]
            score += self.idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self.avg_len))
        return score

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        q = tokenize(query or "")
        if not q:
            return []
        scored = [(self._bm25(q, i), i) for i in range(len(self.chunks))]
        scored = [s for s in scored if s[0] > 0]
        scored.sort(key=lambda s: -s[0])
        results = []
        for score, i in scored[:top_k]:
            c = self.chunks[i]
            in_effect = c.effective_date <= self.today
            hit = {
                "doc_id": c.doc_id,
                "section": c.section,
                "title": c.title,
                "doc_type": c.doc_type,
                "heading": f"{c.section} {c.heading}",
                "text": c.text,
                "in_effect": in_effect,
                "score": round(score, 2),
            }
            if not in_effect:
                hit["note"] = (f"NOT IN EFFECT YET - starts on {fmt_date(c.effective_date)}. "
                               f"Only mention it as a future change.")
            results.append(hit)
        return results
