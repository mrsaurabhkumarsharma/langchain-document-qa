"""Document question-answering pipeline built with LangChain (demo version).

Loads text documents, splits them into overlapping chunks, embeds them into a
vector store, and answers questions from the best-matching chunks, listing the
sources it used.

Two modes:
  * With OPENAI_API_KEY set: OpenAI embeddings + GPT answer, grounded in the docs.
  * Without a key (--offline, the default fallback): a small TF-IDF retriever
    stands in for the embeddings so the pipeline can be run and inspected
    end-to-end. The retrieval step is printed instead of an LLM answer.

Run:
    pip install -r requirements.txt
    python qa_pipeline.py "What is the refund window for damaged items?"
"""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
# Sample documents shipped with this demo (all fictional content).
DOC_FILES = [BASE_DIR / "refund_policy.txt", BASE_DIR / "onboarding_guide.txt"]

CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
TOP_K = 3


def split_text(text: str, source: str) -> list[dict]:
    """Split text into overlapping chunks, keeping the source name on each."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append({"text": text[start:end], "source": source})
        start = end - CHUNK_OVERLAP
    return [c for c in chunks if c["text"].strip()]


def load_chunks(paths: list[Path]) -> list[dict]:
    chunks = []
    for p in paths:
        chunks.extend(split_text(p.read_text(encoding="utf-8"), p.name))
    return chunks


# ---------- offline retriever: TF-IDF over the chunks (no API key needed) ----------

def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class TfidfRetriever:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.tf = [Counter(tokenize(c["text"])) for c in chunks]
        df: Counter = Counter()
        for counts in self.tf:
            for term in counts:
                df[term] += 1
        n = len(chunks)
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1 for t, d in df.items()}

    def _vector(self, counts: Counter) -> dict[str, float]:
        return {t: tf * self.idf.get(t, 0.0) for t, tf in counts.items()}

    def search(self, query: str, k: int = TOP_K) -> list[dict]:
        qv = self._vector(Counter(tokenize(query)))
        qnorm = math.sqrt(sum(v * v for v in qv.values())) or 1.0
        scored = []
        for chunk, counts in zip(self.chunks, self.tf):
            dv = self._vector(counts)
            dnorm = math.sqrt(sum(v * v for v in dv.values())) or 1.0
            dot = sum(qv.get(t, 0.0) * dv[t] for t in dv)
            scored.append((dot / (qnorm * dnorm), chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [{"score": round(s, 3), **c} for s, c in scored[:k] if s > 0]


def answer_offline(question: str, chunks: list[dict]) -> None:
    retriever = TfidfRetriever(chunks)
    hits = retriever.search(question)
    if not hits:
        print("No relevant passage found in the documents.")
        return
    print(f"Question: {question}\n")
    print("Top matching passages (offline mode, no LLM call):")
    for i, h in enumerate(hits, 1):
        print(f"\n[{i}] source: {h['source']}  (score {h['score']})")
        print("    " + " ".join(h["text"].split())[:300])
    sources = sorted({h["source"] for h in hits})
    print("\nSources: " + ", ".join(sources))


# ---------- full mode: LangChain + OpenAI ----------

def answer_with_llm(question: str, paths: list[Path]) -> None:
    from langchain_community.document_loaders import TextLoader
    from langchain_community.vectorstores import FAISS
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    docs = []
    for p in paths:
        docs.extend(TextLoader(str(p), encoding="utf-8").load())
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    splits = splitter.split_documents(docs)

    store = FAISS.from_documents(splits, OpenAIEmbeddings())
    retriever = store.as_retriever(search_kwargs={"k": TOP_K})

    relevant = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in relevant)
    prompt = (
        "Answer the question using only the context below. If the context does "
        "not contain the answer, say so.\n\nContext:\n" + context + "\n\nQuestion: " + question
    )
    answer = ChatOpenAI(model="gpt-4o-mini", temperature=0).invoke(prompt)
    print(f"Question: {question}\n\nAnswer:\n{answer.content}")
    sources = sorted({Path(d.metadata.get("source", "?")).name for d in relevant})
    print("\nSources: " + ", ".join(sources))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions over the sample documents.")
    parser.add_argument("question", help="Question in plain language")
    parser.add_argument("--offline", action="store_true", help="Force offline TF-IDF mode (no API key)")
    args = parser.parse_args()

    import os
    if args.offline or not os.environ.get("OPENAI_API_KEY"):
        answer_offline(args.question, load_chunks(DOC_FILES))
    else:
        answer_with_llm(args.question, DOC_FILES)


if __name__ == "__main__":
    main()
