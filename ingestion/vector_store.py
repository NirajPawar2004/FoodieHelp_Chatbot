"""
Vector Store for FoodieHelp AI
Manages sentence-transformer embeddings, persistent ChromaDB storage,
and ultra-lightweight precomputed semantic search for serverless (Vercel/Netlify).
"""

from __future__ import annotations

import os
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import List, Dict, Any, Optional, Set, Tuple

try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
except ImportError:
    chromadb = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

from google import genai
from google.genai import types
from config.settings import settings
from ingestion.document_loader import DocumentLoader, LoadedDocument
from ingestion.text_chunker import TextChunker, DocumentChunk


class VectorStore:
    """Hybrid Vector Store supporting ChromaDB and serverless precomputed vector indices."""

    _instance: Optional["VectorStore"] = None
    _embedder: Optional[Any] = None

    def __new__(cls, *args, **kwargs):
        """Singleton pattern so the embedding model is loaded only once in memory."""
        if cls._instance is None:
            cls._instance = super(VectorStore, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(
        self,
        persist_dir: Optional[Path] = None,
        collection_name: Optional[str] = None,
        model_name: Optional[str] = None
    ):
        if getattr(self, "_initialized", False):
            return

        self.persist_dir = Path(persist_dir) if persist_dir else settings.CHROMA_PERSIST_DIR
        self.collection_name = collection_name or settings.CHROMA_COLLECTION_NAME
        self.model_name = model_name or settings.EMBEDDING_MODEL_NAME
        self._cached_index: Optional[List[Dict[str, Any]]] = None
        self._hybrid_cache: Optional[Dict[str, Any]] = None
        self._query_embed_cache: Dict[str, List[float]] = {}
        self._genai_client: Optional[genai.Client] = None

        self.embedder = None
        self.client = None
        self.collection = None

        # Only initialize heavy local SentenceTransformer + ChromaDB if available and not in serverless mode
        if chromadb is not None and SentenceTransformer is not None and not getattr(settings, "IS_SERVERLESS", False):
            try:
                self.persist_dir.mkdir(parents=True, exist_ok=True)
                print(f"[VectorStore] Loading embedding model: {self.model_name}...")
                self.embedder = SentenceTransformer(self.model_name)
                self.client = chromadb.PersistentClient(path=str(self.persist_dir))
                self.collection = self.client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
                print(f"[VectorStore] ChromaDB initialized at {self.persist_dir} (Collection: {self.collection_name})")
            except Exception as e:
                print(f"[VectorStore] Note: Local ChromaDB init skipped ({e}). Using serverless precomputed index.")
        else:
            print("[VectorStore] Serverless/Lightweight mode active: Using precomputed vector index.")

        self._initialized = True

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Compute normalized vector embeddings for a list of strings."""
        if not texts:
            return []
        if self.embedder is not None:
            embeddings = self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return embeddings.tolist()
        return []

    def _load_precomputed_index(self) -> List[Dict[str, Any]]:
        """Load precomputed policy chunks and embeddings from JSON file."""
        if self._cached_index is not None:
            return self._cached_index
        index_file = settings.PRECOMPUTED_INDEX_FILE
        if index_file.exists():
            try:
                with open(index_file, "r", encoding="utf-8") as f:
                    self._cached_index = json.load(f)
                    return self._cached_index
            except Exception as e:
                print(f"[VectorStore] Failed loading precomputed index: {e}")
        return []

    @staticmethod
    def _hybrid_tokenize(text_val: str) -> List[str]:
        from services.semantic_nlu import SemanticNLU
        raw_toks = re.findall(r"[a-z0-9]+|[\u0900-\u097F]+", (text_val or "").lower())
        return [SemanticNLU._stem_token(t) for t in raw_toks if len(t) > 1 or t.isdigit()]

    @staticmethod
    def _char_ngrams(text_val: str, n: int = 3) -> Counter:
        cleaned = re.sub(r"\s+", " ", (text_val or "").lower()).strip()
        if len(cleaned) < n:
            return Counter([cleaned]) if cleaned else Counter()
        return Counter(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))

    def _get_or_build_hybrid_index(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Build lightweight pure-Python BM25 + Character N-Gram TF-IDF index in memory once (~1-2ms)."""
        if self._hybrid_cache is not None and len(self._hybrid_cache.get("docs", [])) == len(chunks):
            return self._hybrid_cache

        docs: List[Dict[str, Any]] = []
        df_words: Counter = Counter()
        df_grams: Counter = Counter()
        total_len = 0

        for item in chunks:
            meta = item.get("metadata", {}) or {}
            title = str(meta.get("title", ""))
            aliases = str(meta.get("aliases", "")).replace("|", " ")
            src_name = str(meta.get("source", "")).replace("_", " ").replace(".", " ")
            combined = f"{title} {aliases} {item.get('text', '')} {src_name}"

            words = self._hybrid_tokenize(combined)
            grams = self._char_ngrams(f"{title} {aliases} {item.get('text', '')}", n=3)
            tf_words = Counter(words)

            df_words.update(tf_words.keys())
            df_grams.update(grams.keys())
            total_len += max(1, len(words))

            docs.append({
                "item": item,
                "tf_words": tf_words,
                "doc_len": max(1, len(words)),
                "grams": grams,
                "title_aliases_tokens": set(self._hybrid_tokenize(f"{title} {aliases}")),
                "aliases_list": [a.strip().lower() for a in str(meta.get("aliases", "")).split("|") if a.strip()],
            })

        n_docs = max(1, len(chunks))
        avgdl = total_len / n_docs
        idf_grams = {g: math.log((n_docs + 1) / (df + 1)) + 1.0 for g, df in df_grams.items()}
        for d in docs:
            vec = {g: cnt * idf_grams.get(g, 1.0) for g, cnt in d["grams"].items()}
            d["gram_vec"] = vec
            d["gram_norm"] = math.sqrt(sum(v * v for v in vec.values())) or 1.0

        self._hybrid_cache = {
            "docs": docs,
            "n_docs": n_docs,
            "avgdl": avgdl,
            "df_words": df_words,
            "idf_grams": idf_grams,
        }
        return self._hybrid_cache

    def _search_precomputed(
        self,
        query: str,
        top_k: int = 4,
        similarity_threshold: float = 0.35
    ) -> List[Dict[str, Any]]:
        """
        True hybrid retrieval over precomputed KB chunks combining:
        1) BM25 normalized keyword scoring,
        2) Character 3-gram TF-IDF cosine similarity (handles typos, inflections, Hindi/Hinglish),
        3) Precomputed Gemini semantic embeddings (`gemini-embedding-001`) fused when configured.
        """
        chunks = self._load_precomputed_index()
        if not chunks:
            return []

        from services.language_service import language_service
        h_index = self._get_or_build_hybrid_index(chunks)
        n_docs = h_index["n_docs"]
        avgdl = h_index["avgdl"]
        df_words = h_index["df_words"]
        idf_grams = h_index["idf_grams"]

        normalized_query = language_service.normalize_for_nlu(query)
        raw_q = f"{normalized_query} {query.lower()}"
        stopwords = {
            "what", "is", "your", "the", "a", "an", "can", "i", "get", "for", "and",
            "or", "do", "you", "how", "in", "on", "of", "to", "was", "were", "are",
            "am", "still", "if", "has", "have", "had", "only", "been", "my", "about",
            "tell", "me", "please", "it", "its", "there", "that", "this", "with",
            "from", "by", "as", "be", "at", "all", "one", "ago", "when", "does",
            "will", "would", "could", "should", "they", "we", "our", "any", "some",
            "long", "take", "kya", "hai", "karu", "mein", "ek", "hua", "की", "में", "एक",
        }
        q_toks = [t for t in self._hybrid_tokenize(raw_q) if t not in stopwords]
        if not q_toks:
            q_toks = self._hybrid_tokenize(raw_q)
        if not q_toks:
            return []
        q_set = set(q_toks)

        q_grams = self._char_ngrams(raw_q, n=3)
        q_gram_vec = {g: cnt * idf_grams.get(g, 1.0) for g, cnt in q_grams.items() if g in idf_grams}
        q_gram_norm = math.sqrt(sum(v * v for v in q_gram_vec.values())) or 1.0

        # Stage A: Pure-Python BM25 + Char 3-Gram TF-IDF (~1ms)
        k1, b = 1.5, 0.75
        lexical_candidates: Dict[str, Dict[str, Any]] = {}
        raw_low = query.lower().strip()

        for d in h_index["docs"]:
            item = d["item"]
            cid = item["chunk_id"]
            meta = item.get("metadata", {}) or {}
            tf_words = d["tf_words"]
            dl = d["doc_len"]

            bm25 = 0.0
            matched_count = 0
            for qt in q_set:
                f = tf_words.get(qt, 0)
                if f > 0:
                    matched_count += 1
                    df = df_words.get(qt, 1)
                    idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                    bm25 += idf * ((f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * (dl / avgdl))))

            dot_g = sum(qv * d["gram_vec"].get(g, 0.0) for g, qv in q_gram_vec.items())
            gram_sim = dot_g / (q_gram_norm * d["gram_norm"]) if q_gram_vec else 0.0

            bm25_norm = min(1.0, bm25 / max(2.2, len(q_set) * 1.15)) if matched_count else 0.0
            alias_exact = 0.16 if any(a in raw_low or a in normalized_query for a in d["aliases_list"]) else 0.0
            title_bonus = 0.10 if q_set.intersection(d["title_aliases_tokens"]) else 0.0
            canonical_bonus = 0.06 if meta.get("is_article") else 0.0

            hybrid_score = min(1.0, 0.52 * bm25_norm + 0.34 * gram_sim + alias_exact + title_bonus + canonical_bonus)
            lexical_candidates[cid] = {
                "chunk_id": cid,
                "text": item["text"],
                "metadata": meta,
                "hybrid_lex_score": hybrid_score,
                "matched_tokens": matched_count,
                "gram_sim": gram_sim,
            }

        best_lex = max((v["hybrid_lex_score"] for v in lexical_candidates.values()), default=0.0)

        # Stage B: Gemini semantic embeddings ONLY when configured AND (cache hit OR hybrid confidence < 0.72)
        q_emb = self._query_embed_cache.get(raw_low)
        use_semantic = settings.is_gemini_configured() and (q_emb is not None or best_lex < 0.72)
        semantic_scores: Dict[str, float] = {}
        if use_semantic:
            try:
                if q_emb is None:
                    if self._genai_client is None:
                        self._genai_client = genai.Client(
                            api_key=settings.GEMINI_API_KEY,
                            http_options=types.HttpOptions(timeout=2500),
                        )
                    res = self._genai_client.models.embed_content(model="gemini-embedding-001", contents=query)
                    q_emb = res.embeddings[0].values
                    if len(self._query_embed_cache) >= 512:
                        self._query_embed_cache.pop(next(iter(self._query_embed_cache)))
                    self._query_embed_cache[raw_low] = q_emb
                norm_q = math.sqrt(sum(x * x for x in q_emb))
                for item in chunks:
                    c_emb = item.get("embedding", [])
                    if not c_emb:
                        continue
                    dot = sum(x * y for x, y in zip(q_emb, c_emb))
                    norm_c = math.sqrt(sum(y * y for y in c_emb))
                    sim = dot / (norm_q * norm_c) if norm_q and norm_c else 0.0
                    semantic_scores[item["chunk_id"]] = max(0.0, float(sim))
            except Exception as e:
                print(f"[VectorStore] Gemini embedding search skipped/fallback: {type(e).__name__}")

        # Stage C: Fuse semantic + hybrid lexical scores with deduplication & conflict filtering
        fused_results: List[Dict[str, Any]] = []
        lex_cutoff = min(float(similarity_threshold), 0.23)
        sem_cutoff = max(float(similarity_threshold), 0.56)

        for cid, cand in lexical_candidates.items():
            lex_s = cand["hybrid_lex_score"]
            sem_s = semantic_scores.get(cid, 0.0)
            if sem_s > 0.0:
                combined = round(0.62 * sem_s + 0.38 * lex_s, 4)
                passes = sem_s >= sem_cutoff or (cand["matched_tokens"] >= 1 and lex_s >= max(lex_cutoff, 0.28))
            else:
                combined = round(lex_s, 4)
                passes = (
                    (cand["matched_tokens"] >= 1 and lex_s >= lex_cutoff)
                    or (cand["gram_sim"] >= 0.36 and lex_s >= max(lex_cutoff, 0.30))
                )

            if passes:
                fused_results.append({
                    "chunk_id": cid,
                    "text": cand["text"],
                    "metadata": cand["metadata"],
                    "similarity": min(1.0, combined),
                    "distance": round(max(0.0, 1.0 - min(1.0, combined)), 4),
                    "retrieval_mode": "hybrid_semantic+lexical" if sem_s > 0.0 else "hybrid_bm25+ngram",
                })

        non_conflict = [s for s in fused_results if not s["metadata"].get("conflict_flagged", False)]
        ranked = non_conflict if non_conflict else fused_results
        ranked.sort(key=lambda x: (1 if x["metadata"].get("is_article") else 0, x["similarity"]), reverse=True)

        deduped: List[Dict[str, Any]] = []
        seen_keys: Set[str] = set()
        for r in ranked:
            art_id = (r.get("metadata") or {}).get("article_id")
            k = f"art:{art_id}" if art_id else f"chunk:{r['chunk_id']}"
            if k in seen_keys:
                continue
            seen_keys.add(k)
            deduped.append(r)
            if len(deduped) >= top_k:
                break
        return deduped

    def build_precomputed_index(self, chunks: List[DocumentChunk]) -> Path:
        """
        Generate Gemini semantic embeddings (when key is configured) and save
        the updated precomputed retrieval index to data/knowledge_base_index.json.
        """
        client = None
        if settings.is_gemini_configured():
            try:
                client = genai.Client(
                    api_key=settings.GEMINI_API_KEY,
                    http_options=types.HttpOptions(timeout=10000),
                )
            except Exception as e:
                print(f"[VectorStore] Could not init Gemini client for precomputed index: {e}")

        entries: List[Dict[str, Any]] = []
        for chunk in chunks:
            emb: List[float] = []
            if client is not None:
                try:
                    res = client.models.embed_content(model="gemini-embedding-001", contents=chunk.text)
                    emb = list(res.embeddings[0].values)
                except Exception as e:
                    print(f"[VectorStore] Embedding generation skipped for {chunk.chunk_id}: {e}")
            entries.append({
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "metadata": chunk.metadata,
                "embedding": emb,
            })

        settings.PRECOMPUTED_INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(settings.PRECOMPUTED_INDEX_FILE, "w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False)
        self._cached_index = entries
        self._query_embed_cache.clear()
        return settings.PRECOMPUTED_INDEX_FILE

    def add_chunks(self, chunks: List[DocumentChunk]) -> int:
        """Add text chunks into ChromaDB if available."""
        if not chunks or self.collection is None:
            return 0

        existing_ids = set(self.collection.get()["ids"])
        new_chunks = [c for c in chunks if c.chunk_id not in existing_ids]

        if not new_chunks:
            return 0

        ids = [c.chunk_id for c in new_chunks]
        documents = [c.text for c in new_chunks]
        metadatas = [c.metadata for c in new_chunks]
        embeddings = self.embed_texts(documents)

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        return len(new_chunks)

    def is_document_indexed(self, source_name: str) -> bool:
        """Check if any chunks for this document already exist."""
        if self.collection is not None:
            try:
                results = self.collection.get(where={"source": source_name}, limit=1)
                return len(results["ids"]) > 0
            except Exception:
                pass

        chunks = self._load_precomputed_index()
        return any(c.get("metadata", {}).get("source") == source_name for c in chunks)

    def get_indexed_sources(self) -> List[str]:
        """Return list of distinct source document filenames indexed."""
        if self.collection is not None:
            try:
                data = self.collection.get(include=["metadatas"])
                sources = set()
                for meta in data.get("metadatas", []):
                    if meta and "source" in meta:
                        sources.add(meta["source"])
                if sources:
                    return sorted(list(sources))
            except Exception:
                pass

        chunks = self._load_precomputed_index()
        return sorted(list(set(c["metadata"]["source"] for c in chunks if "source" in c.get("metadata", {}))))

    def get_stats(self) -> Dict[str, Any]:
        """Return summary statistics of the vector store."""
        if self.collection is not None:
            try:
                count = self.collection.count()
                sources = self.get_indexed_sources()
                return {
                    "total_chunks": count,
                    "total_documents": len(sources),
                    "sources": sources,
                    "collection_name": self.collection_name,
                    "embedding_model": self.model_name
                }
            except Exception:
                pass

        chunks = self._load_precomputed_index()
        sources = self.get_indexed_sources()
        return {
            "total_chunks": len(chunks),
            "total_documents": len(sources),
            "sources": sources,
            "collection_name": "precomputed_vector_index",
            "embedding_model": "gemini-embedding-001"
        }

    def clear_collection(self) -> None:
        """Clear the collection for safe re-indexing."""
        if self.client is not None:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print(f"[VectorStore] Cleared collection {self.collection_name}.")

    def search(
        self,
        query: str,
        top_k: int = 4,
        similarity_threshold: float = 0.35
    ) -> List[Dict[str, Any]]:
        """
        Search for top-k chunks most semantically similar to query.
        Applies similarity threshold filter.
        """
        if not query.strip():
            return []

        # Use ChromaDB if available and populated
        if self.collection is not None and self.embedder is not None:
            try:
                total_count = self.collection.count()
                if total_count > 0:
                    query_embedding = self.embed_texts([query])
                    fetch_n = min(max(top_k * 5, 20), total_count)
                    results = self.collection.query(
                        query_embeddings=query_embedding,
                        n_results=fetch_n,
                        include=["documents", "metadatas", "distances"]
                    )

                    matched_chunks: List[Dict[str, Any]] = []
                    ids = results.get("ids", [[]])[0]
                    docs = results.get("documents", [[]])[0]
                    metas = results.get("metadatas", [[]])[0]
                    distances = results.get("distances", [[]])[0]

                    for chunk_id, text, metadata, distance in zip(ids, docs, metas, distances):
                        similarity = round(1.0 - float(distance), 4)
                        if similarity >= similarity_threshold:
                            matched_chunks.append({
                                "chunk_id": chunk_id,
                                "text": text,
                                "metadata": metadata,
                                "similarity": similarity,
                                "distance": round(float(distance), 4)
                            })

                    non_conflict = [c for c in matched_chunks if not (c.get("metadata") or {}).get("conflict_flagged", False)]
                    if non_conflict:
                        non_conflict.sort(key=lambda x: (1 if (x.get("metadata") or {}).get("is_article") else 0, x["similarity"]), reverse=True)
                        return non_conflict[:top_k]
                    pre_hits = self._search_precomputed(query, top_k, similarity_threshold)
                    if pre_hits:
                        return pre_hits
                    if matched_chunks:
                        matched_chunks.sort(key=lambda x: x["similarity"], reverse=True)
                        return matched_chunks[:top_k]
            except Exception as e:
                print(f"[VectorStore] Chroma query exception, using precomputed fallback: {e}")

        # Fallback to precomputed semantic index (Vercel/Netlify/Offline/Hindi multilingual)
        return self._search_precomputed(query, top_k, similarity_threshold)


def index_directory(
    directory_path: Optional[Path] = None,
    force_reindex: bool = False,
    rebuild_precomputed: bool = False,
) -> Dict[str, Any]:
    """Helper to load, chunk, and index all documents from knowledge_base directory."""
    dir_path = Path(directory_path) if directory_path else settings.KNOWLEDGE_BASE_DIR
    vstore = VectorStore()

    if force_reindex and vstore.collection is not None:
        vstore.clear_collection()

    loader = DocumentLoader()
    chunker = TextChunker(chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP)

    docs = loader.load_directory(dir_path)
    chunks = chunker.chunk_documents(docs)
    added_count = vstore.add_chunks(chunks)

    if rebuild_precomputed or (force_reindex and not settings.PRECOMPUTED_INDEX_FILE.exists()):
        vstore.build_precomputed_index(chunks)

    stats = vstore.get_stats()
    stats["newly_added_chunks"] = added_count
    return stats
