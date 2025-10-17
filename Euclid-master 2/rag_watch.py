#!/usr/bin/env python3
# RAG Watcher: drop files into ./docs, they get indexed into Chroma, ask questions, get LLM answers.

import os, re, uuid, time, threading, queue
from pathlib import Path
from typing import List, Optional, Tuple

# ────────────────────────────── Config ──────────────────────────────
DOCS_DIR = Path("docs")                 # folder users drop files into
DB_DIR   = Path("chroma_db")            # where vectors persist
EMBEDDER_MODEL = "all-MiniLM-L6-v2"     # small+fast local embeddings
TOP_K = 5                                # how many chunks to retrieve
CHUNK_SIZE = 900                         # ~ characters per chunk
CHUNK_OVERLAP = 150
DEFAULT_MODEL = "gpt-4o-mini"            # used if OPENAI_MODEL not set
SUPPORTED_SUFFIXES = {".pdf", ".docx", ".txt", ".md"}
# ────────────────────────────────────────────────────────────────────

# Load .env for OPENAI_API_KEY, OPENAI_MODEL, etc.
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# Globals set in build_or_load_chroma()
_chroma_client = None
_collection = None
_embedder = None

# ───────────────────── Text extraction & chunking ───────────────────
def load_text_from_file(path: Path) -> str:
    suf = path.suffix.lower()
    try:
        if suf == ".pdf":
            import fitz  # PyMuPDF
            # open/close safely and extract plain text for each page
            with fitz.open(str(path)) as doc:
                return "\n".join(page.get_text("text") or "" for page in doc)

        elif suf == ".docx":
            import docx
            doc = docx.Document(str(path))
            return "\n".join(p.text for p in doc.paragraphs)

        elif suf in {".txt", ".md"}:
            return path.read_text(encoding="utf-8", errors="ignore")

    except Exception as e:
        print(f"[extract] Failed to read {path.name}: {e}")
    return ""


def clean_text(t: str) -> str:
    t = t.replace("\x00", "")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

def chunk_text(text: str, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> List[str]:
    chunks, i, n = [], 0, len(text)
    while i < n:
        end = min(n, i + size)
        chunk = text[i:end]
        # snap to a sentence boundary if possible
        if end < n:
            period = text.rfind(".", i, end)
            if period != -1 and period > i + int(size * 0.6):
                chunk = text[i:period+1]
                end = period + 1
        chunk = chunk.strip()
        if chunk:
            chunks.append(chunk)
        i = max(end - overlap, end)
    return chunks

def list_docs(folder: Path) -> List[Path]:
    return [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES]

# ─────────────────────── Chroma + Embeddings ────────────────────────
def build_or_load_chroma():
    global _chroma_client, _collection, _embedder
    import chromadb
    from sentence_transformers import SentenceTransformer

    DB_DIR.mkdir(parents=True, exist_ok=True)
    _chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
    _collection = _chroma_client.get_or_create_collection(
        name="my_docs",
        metadata={"hnsw:space": "cosine"}
    )
    _embedder = SentenceTransformer(EMBEDDER_MODEL)

def embed_texts(texts: List[str]) -> List[List[float]]:
    return _embedder.encode(texts, normalize_embeddings=True).tolist()

def chroma_count() -> int:
    return _collection.count()

def _delete_source(source: str) -> int:
    # Remove all vectors with metadata.source == source
    try:
        res = _collection.get(include=["metadatas","ids"])
        ids_to_delete = [rid for rid, md in zip(res["ids"], res["metadatas"]) if (md or {}).get("source") == source]
        if ids_to_delete:
            _collection.delete(ids=ids_to_delete)
            return len(ids_to_delete)
    except Exception as e:
        print(f"[index] delete_source error for {source}: {e}")
    return 0

def ingest_file(path: Path) -> int:
    text = clean_text(load_text_from_file(path))
    if not text:
        print(f"[index] Skipped (no text): {path.name}")
        return 0
    removed = _delete_source(str(path))
    if removed:
        print(f"[index] Removed {removed} old chunk(s) for {path.name}")
    chunks = chunk_text(text)
    ids = [str(uuid.uuid4()) for _ in chunks]
    metadatas = [{"source": str(path), "chunk_idx": i} for i in range(len(chunks))]
    vectors = embed_texts(chunks)
    _collection.add(ids=ids, documents=chunks, metadatas=metadatas, embeddings=vectors)
    print(f"[index] {path.name}: ingested {len(chunks)} chunk(s)")
    return len(chunks)

def reindex_all() -> int:
    files = list_docs(DOCS_DIR)
    total = 0
    for f in files:
        total += ingest_file(f)
    print(f"[index] Reindex complete. Total chunks: {total}")
    return total

def search(query: str, top_k: int = TOP_K):
    qvec = embed_texts([query])[0]
    res = _collection.query(
        query_embeddings=[qvec], n_results=top_k,
        include=["documents","metadatas","distances"]
    )
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    return list(zip(docs, metas, dists))

# ───────────────────────────── LLM Answering ────────────────────────
def answer_with_llm(question: str, context: str) -> Optional[str]:
    """Return an LLM-grounded answer if OPENAI_API_KEY is set; else None."""
    if not os.environ.get("OPENAI_API_KEY"):
        return None
    try:
        from openai import OpenAI
        client = OpenAI()  # picks up env vars
        model = os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)

        system_prompt = (
            "You are a concise assistant. Use ONLY the provided context. "
            "Cite facts directly and say 'I don't know' if the answer is not in the context."
        )
        user_msg = f"Context:\n{context}\n\nQuestion: {question}"
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role":"system","content":system_prompt},
                      {"role":"user","content":user_msg}],
            temperature=0.2,
        )
        ans = resp.choices[0].message.content or ""
        return ans.strip()
    except Exception as e:
        print(f"[llm] Error: {e}")
        return None

# ───────────────────────────── File Watcher ─────────────────────────
class IndexEventHandler:
    def __init__(self, work_q: "queue.Queue[Path]"):
        self.work_q = work_q
    def on_created(self, path: Path):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            print(f"[watch] Detected new file: {path.name}")
            self.work_q.put(path)
    def on_modified(self, path: Path):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            print(f"[watch] Detected change: {path.name}")
            self.work_q.put(path)

def start_watcher(work_q: "queue.Queue[Path]"):
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler

    class _Handler(FileSystemEventHandler):
        def on_created(self, event):
            if not event.is_directory:
                IndexEventHandler(work_q).on_created(Path(event.src_path))
        def on_modified(self, event):
            if not event.is_directory:
                IndexEventHandler(work_q).on_modified(Path(event.src_path))

    handler = _Handler()
    observer = Observer()
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    observer.schedule(handler, str(DOCS_DIR), recursive=True)
    observer.start()
    print(f"[watch] Watching {DOCS_DIR.resolve()} for new/changed files...")
    return observer

def worker_loop(work_q: "queue.Queue[Path]"):
    while True:
        path = work_q.get()
        try:
            if path is None:
                return
            time.sleep(0.3)  # tiny buffer while file writes finish
            if path.exists():
                ingest_file(path)
        finally:
            work_q.task_done()

# ────────────────────────────── CLI / Main ──────────────────────────
BANNER = """
RAG Watcher
-----------
Drop PDF/DOCX/TXT/MD files into the 'docs/' folder. They will be auto-indexed.

Commands:
  :help      show this message
  :count     show vector count
  :reindex   rebuild the index from current docs/
  :quit      exit (also: quit, exit, q)

Ask questions by just typing them.
"""

def main():
    build_or_load_chroma()
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # Create a sample doc if folder is empty
    if not any(DOCS_DIR.glob("*")):
        (DOCS_DIR / "sample.txt").write_text(
            "Sample doc: Retrieval-Augmented Generation (RAG) pairs a vector search over your documents "
            "with a language model. It improves accuracy by grounding answers in your data.",
            encoding="utf-8"
        )
        print("[init] Created docs/sample.txt")

    print(f"[init] OPENAI key present: {bool(os.environ.get('OPENAI_API_KEY'))}")
    print(f"[init] Model: {os.environ.get('OPENAI_MODEL', DEFAULT_MODEL)}")
    print(f"[init] Current vectors: {chroma_count()}")
    print("[init] Initial scan & ingest (idempotent)...")
    reindex_all()

    work_q: "queue.Queue[Path]" = queue.Queue()
    observer = start_watcher(work_q)
    worker = threading.Thread(target=worker_loop, args=(work_q,), daemon=True)
    worker.start()

    print(BANNER)
    try:
        while True:
            q = input("> ").strip()
            if not q:
                continue

            # exit aliases
            if q.lower() in {"exit", "quit", "q", ":q", ":quit"}:
                break

            # commands
            if q.startswith(":"):
                cmd = q.lower()
                if cmd in {":help", ":h"}:
                    print(BANNER)
                elif cmd == ":count":
                    print(f"[info] Vector count: {_collection.count()}")
                elif cmd == ":reindex":
                    try:
                        _chroma_client.delete_collection("my_docs")
                    except Exception:
                        pass
                    build_or_load_chroma()
                    reindex_all()
                elif cmd == ":quit":
                    break
                else:
                    print("[info] Unknown command. Try :help")
                continue

            # search + answer
            hits = search(q, top_k=TOP_K)
            if not hits:
                print("[search] No matches.")
                continue

            context = "\n\n---\n\n".join(h[0] for h in hits)
            sources = "\n".join(
                f"- {h[1].get('source')} (chunk {h[1].get('chunk_idx')}) [score={h[2]:.4f}]"
                for h in hits
            )

            ans = answer_with_llm(q, context)
            if ans:
                print("\n[Answer]\n" + ans)
            else:
                print("\n[Top Context]\n" + (context[:2000] + ("..." if len(context) > 2000 else "")))
                print("\n[Prompt to paste into your LLM]:")
                print(f"You are a helpful assistant. Use ONLY the context to answer.\n\nContext:\n{context}\n\nQuestion: {q}\nAnswer:")
            print("\n[Sources]\n" + sources + "\n")

    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        try:
            observer.stop()
            observer.join(timeout=2)
        except Exception:
            pass
        work_q.put(None)
        print("\n[shutdown] Bye!")

if __name__ == "__main__":
    main()
