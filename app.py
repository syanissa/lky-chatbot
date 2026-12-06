"""
What Lee Kuan Yew Would Say?

This is an RAG chatbot act as Lee Kuan Yew, former Prime Minister in Singapore.

On start-up, this app downloads the PDFs listed in data/sources.csv from their original
National Archives of Singapore URLs, builds the vector index IN MEMORY, and then serves a
Gradio chat window. No speech text is stored in this repository.
"""

import csv
import io
import os
import re
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

import chromadb
import gradio as gr
import requests
from google import genai
from google.genai import types
from pypdf import PdfReader

# in order to be run on Spaces using ZeroGPU
try:
    import spaces

    @spaces.GPU
    def _gpu_placeholder():
        return None
except ImportError: 
    pass

ROOT = Path(__file__).resolve().parent
SOURCES_CSV = ROOT / "data" / "sources.csv"
PROFILE_MD = ROOT / "data" / "profile.md"
PROMPT_MD = ROOT / "prompts" / "persona_system_prompt.md"
PDF_DIR = Path("/tmp/lky_pdfs")

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
MIN_CHARS = 500
TOP_K = 5
MAX_DISTANCE = 0.75
PROFILE_K = 6
PROFILE_MAX_DISTANCE = 0.9
DOWNLOAD_PAUSE = 1.0

MODEL = os.environ.get("MODEL", "")
API_KEY = os.environ.get("GEMINI_API_KEY", "")
if not MODEL or not API_KEY:
    raise RuntimeError("Set the Space secret GEMINI_API_KEY and the variable MODEL.")

client = genai.Client(api_key=API_KEY)
SYSTEM_PROMPT = PROMPT_MD.read_text(encoding="utf-8")


# EXTRACT DATA
def extract_text(pdf_path):
    reader = PdfReader(str(pdf_path))
    text = "\n".join((page.extract_text() or "") for page in reader.pages)
    text = re.sub(r"\d*\s*lky\s*[\\/]\s*\d{4}\s*[\\/]\s*\S*?\.doc", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"This is a transcript provided for the information[^.]*\.", " ", text)
    text = re.sub(r"-\n(\w)", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    return text.strip()


def split_text(text):
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
            if cut > CHUNK_SIZE * 0.6:
                end = start + cut + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks


def download_pdf(url):
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(unquote(urlparse(url).path)).stem
    path = PDF_DIR / f"{stem}.pdf"
    if path.exists() and path.stat().st_size > 1000:
        return stem, path
    r = requests.get(url, headers={"User-Agent": "lky-chatbot-student-project/1.0"}, timeout=60)
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        raise ValueError("response is not a PDF")
    path.write_bytes(r.content)
    time.sleep(DOWNLOAD_PAUSE)
    return stem, path


def add_in_batches(collection, ids, documents, metadatas):
    for i in range(0, len(ids), 100):
        collection.add(ids=ids[i:i + 100], documents=documents[i:i + 100], metadatas=metadatas[i:i + 100])

# BUILD CHUNKS
def build_index():
    collection = chromadb.EphemeralClient().create_collection("lky", metadata={"hnsw:space": "cosine"})

    # biographical/profile facts
    facts = []
    if PROFILE_MD.exists():
        for line in PROFILE_MD.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line.startswith("- "):
                continue
            text, url = line[2:].strip(), ""
            m = re.search(r"\(source:\s*(\S+)\)\s*$", text)
            if m:
                url, text = m.group(1), text[:m.start()].strip()
            facts.append((text, url))
    if facts:
        add_in_batches(
            collection,
            [f"profile-{i}" for i in range(len(facts))],
            [t for t, _ in facts],
            [{"title": "Biographical profile", "date": "n/a", "source_url": u, "kind": "profile"} for _, u in facts],
        )

    # speeches, download each PDF from its original URL
    raw = SOURCES_CSV.read_text(encoding="utf-8-sig")
    first_line = raw.splitlines()[0] if raw else ""
    delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
    all_rows = list(csv.DictReader(io.StringIO(raw), delimiter=delimiter))
    print(f"sources.csv: {len(all_rows)} rows, delimiter '{delimiter}', "
          f"columns {list(all_rows[0].keys()) if all_rows else None}", flush=True)
    for r in all_rows:   # accept the raw dataset column name too
        if not (r.get("source_url") or "").strip():
            r["source_url"] = (r.get("nas_url") or "").strip()
    rows = [r for r in all_rows
            if (r.get("source_url") or "").strip().lower().split("?")[0].endswith(".pdf")]
    print(f"{len(rows)} rows have a PDF source_url", flush=True)
    seen, ok, failed = set(), 0, []
    for row in rows:
        url = row["source_url"].strip()
        if url in seen:
            continue
        seen.add(url)
        try:
            stem, path = download_pdf(url)
            text = extract_text(path)
            if len(text) < MIN_CHARS:
                raise ValueError("too little text (scanned PDF?)")
            chunks = split_text(text)
            add_in_batches(
                collection,
                [f"{stem}-{i}" for i in range(len(chunks))],
                chunks,
                [{"title": (row.get("title") or stem).strip(), "date": (row.get("date") or "unknown").strip(),
                  "source_url": url, "kind": "speech"} for _ in chunks],
            )
            ok += 1
            print(f"indexed {stem}: {len(chunks)} chunks", flush=True)
        except Exception as e:
            failed.append(url)
            print(f"FAILED {url}: {e}", flush=True)
    print(f"Index ready: {ok} documents, {len(facts)} profile facts, {len(failed)} failed", flush=True)
    return collection


#RETRIEVAL AND ANSWERING
def call_gemini(contents, system=None, temperature=0.4):
    for attempt in range(4):
        try:
            r = client.models.generate_content(
                model=MODEL, contents=contents,
                config=types.GenerateContentConfig(system_instruction=system, temperature=temperature,
                                                   max_output_tokens=2048))
            return (r.text or "").strip()
        except Exception as e:
            if attempt < 3 and any(c in str(e) for c in ("429", "500", "503")):
                time.sleep(10 * (attempt + 1))
            else:
                raise


def retrieve(collection, query):
    hits = []
    for where, n, max_d in (({"kind": "speech"}, TOP_K, MAX_DISTANCE),
                            ({"kind": "profile"}, PROFILE_K, PROFILE_MAX_DISTANCE)):
        res = collection.query(query_texts=[query], n_results=n, where=where)
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            if dist <= max_d:
                hits.append({"text": doc, "meta": meta, "distance": dist})
    return hits


def format_context(hits):
    if not hits:
        return "(no relevant passages found)"
    return "\n\n".join(f"[{i}] {h['meta']['title']} ({h['meta']['date']})\n{h['text']}"
                       for i, h in enumerate(hits, start=1))


def format_sources(hits):
    seen, lines = set(), []
    for h in hits:
        m = h["meta"]
        if (m["title"], m["date"]) in seen:
            continue
        seen.add((m["title"], m["date"]))
        lines.append(f"- {m['title']} ({m['date']}) {m.get('source_url', '')}".rstrip())
    return "\n".join(lines)


collection = build_index()


def chat(message, history):
    hits = retrieve(collection, message)
    prompt = f"PASSAGES:\n{format_context(hits)}\n\nQUESTION: {message}"
    text = call_gemini(prompt, system=SYSTEM_PROMPT)
    if hits:
        text += "\n\n**Sources retrieved:**\n" + format_sources(hits)
    return text


demo = gr.ChatInterface(
    chat,
    title="I am Lee Kuan Yew (AI Simulation). What You Wanna Know?",
    description="An RAG chatbot built from a small set of Lee Kuan Yew's speeches and interviews. "
                "You can ask various topic such as education, foreign policy, national development, or whatever you wanna know about what Lee Kuan Yew would do",
    examples=["What did you say about housing for ordinary Singaporeans?",
              "Why is bilingualism important?",
              "When were you born?"],
)

if __name__ == "__main__":
    demo.queue(max_size=20).launch(share=True)
