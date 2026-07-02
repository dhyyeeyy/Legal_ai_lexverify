"""
retriever.py
------------
Retrieves relevant legal chunks from ChromaDB collections.

Collections:
    india_constitution  — Article-level chunks from Constitution of India
    sc_judgments        — One doc per SC Judgment PDF (1950–2024)

Returns RetrievedChunk objects with source metadata for citation display.
"""

from dataclasses import dataclass, field
from typing import List, Optional
import chromadb
from chromadb.utils import embedding_functions


CONSTITUTION_COL = "india_constitution"
JUDGMENTS_COL    = "sc_judgments"

# Retrieval counts per query type
RETRIEVAL_CONFIG = {
    "CITATION_CHECK" : {"constitution": 1, "judgments": 8},
    "DOC_ANALYSIS"   : {"constitution": 4, "judgments": 6},
    "LEGAL_QA"       : {"constitution": 3, "judgments": 5},
    "BIAS_AUDIT"     : {"constitution": 3, "judgments": 6},
    "SUMMARISE"      : {"constitution": 2, "judgments": 4},
}


@dataclass
class RetrievedChunk:
    text       : str
    source     : str          # "Constitution of India" or "SC Judgment"
    label      : str          # article label OR case filename
    year       : str  = ""
    filename   : str  = ""
    metadata   : dict = field(default_factory=dict)
    distance   : float = 0.0

    def citation_label(self) -> str:
        """
        Human-readable citation label for display in the UI.
        Constitution  → "Constitution of India — Article 21"
        SC Judgment   → "SC Judgment — Kesavananda Bharati v. State (1973)"
        """
        if self.source == "Constitution of India":
            return f"Constitution of India — {self.label}"
        else:
            year_tag = f" ({self.year})" if self.year else ""
            name = self.filename.replace(".pdf", "").replace("_", " ").title()
            return f"SC Judgment — {name}{year_tag}"


class LegalRetriever:
    def __init__(
        self,
        chroma_path : str,
        embed_model : str = "all-MiniLM-L6-v2",
        device      : str = "cpu",
    ):
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embed_model,
            device=device,
        )
        self.client = chromadb.PersistentClient(path=chroma_path)

        # Get or create constitution collection
        try:
            self.const_col = self.client.get_collection(
                CONSTITUTION_COL, embedding_function=self.embed_fn
            )
        except Exception:
            print(f"[Retriever] Creating collection '{CONSTITUTION_COL}'")
            self.const_col = self.client.create_collection(
                name=CONSTITUTION_COL,
                embedding_function=self.embed_fn,
                metadata={"hnsw:space": "cosine"}
            )

        # Get or create judgments collection
        try:
            self.judg_col = self.client.get_collection(
                JUDGMENTS_COL, embedding_function=self.embed_fn
            )
        except Exception:
            print(f"[Retriever] Creating collection '{JUDGMENTS_COL}'")
            self.judg_col = self.client.create_collection(
                name=JUDGMENTS_COL,
                embedding_function=self.embed_fn,
                metadata={"hnsw:space": "cosine"}
            )

    def retrieve(
        self,
        query      : str,
        query_type : str,
        k_const    : Optional[int] = None,
        k_judg     : Optional[int] = None,
        k_override : Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """
        Retrieve top-k chunks from both collections.
        Weights are adjusted per query type unless overridden.

        k_override: caps BOTH constitution and judgment chunks to this value.
                    Used for BOTH jurisdiction queries so ChromaDB doesn't
                    drown CourtListener results (pipeline passes k_override=3).
        """
        cfg = RETRIEVAL_CONFIG.get(query_type, RETRIEVAL_CONFIG["LEGAL_QA"])
        k_c = k_override if k_override is not None else (k_const if k_const is not None else cfg["constitution"])
        k_j = k_override if k_override is not None else (k_judg  if k_judg  is not None else cfg["judgments"])
        chunks : List[RetrievedChunk] = []

        # ── Constitution ──────────────────────────────────
        try:
            res = self.const_col.query(
                query_texts=[query],
                n_results=k_c,
                include=["documents", "metadatas", "distances"],
            )
            for doc, meta, dist in zip(
                res["documents"][0],
                res["metadatas"][0],
                res["distances"][0],
            ):
                chunks.append(RetrievedChunk(
                    text     = doc,
                    source   = "Constitution of India",
                    label    = meta.get("article", "Unknown Article"),
                    metadata = meta,
                    distance = dist,
                ))
        except Exception as e:
            print(f"[Retriever] Constitution error: {e}")

        # ── SC Judgments ──────────────────────────────────
        try:
            res = self.judg_col.query(
                query_texts=[query],
                n_results=k_j,
                include=["documents", "metadatas", "distances"],
            )
            for doc, meta, dist in zip(
                res["documents"][0],
                res["metadatas"][0],
                res["distances"][0],
            ):
                chunks.append(RetrievedChunk(
                    text     = doc,
                    source   = "SC Judgment",
                    label    = meta.get("filename", "Unknown").replace(".pdf", ""),
                    year     = meta.get("year", ""),
                    filename = meta.get("filename", ""),
                    metadata = meta,
                    distance = dist,
                ))
        except Exception as e:
            print(f"[Retriever] Judgments error: {e}")

        # Sort by relevance (lower cosine distance = more relevant)
        chunks.sort(key=lambda x: x.distance)
        return chunks
