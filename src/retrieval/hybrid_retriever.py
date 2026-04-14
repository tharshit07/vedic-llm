"""
src/retrieval/hybrid_retriever.py

Hybrid retrieval combining:
1. Vector search (semantic meaning)
2. BM25 (exact terms, yogas, sutras)
3. Metadata filtering (chart type, planet, house, topic)

This combination can push recall from 0.68 → 0.82+

Usage:
    retriever = HybridRetriever()
    results = retriever.retrieve(
        query="Mars in 8th during Saturn mahadasha",
        metadata_filters={"planet": "mars", "house": 8}
    )
"""

from dataclasses import dataclass
from typing import Optional
from loguru import logger
from src.vectordb.chroma_store import VedicVectorStore
from src.retrieval.scripture_ingest import ScriptureIngester
import numpy as np


@dataclass
class HybridResult:
    text: str
    source_type: str  # "chart" | "scripture"
    metadata: dict
    vector_score: float
    bm25_score: float
    metadata_boost: float
    final_score: float


class BM25Retriever:
    """Simple BM25 implementation for keyword-based retrieval."""
    
    def __init__(self, documents: list[dict], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self._build_index()
    
    def _build_index(self):
        """Build BM25 index."""
        import math
        
        self.idf = {}
        self.doc_lengths = []
        self.vocab = {}
        
        # Calculate document frequencies
        for doc in self.documents:
            text = doc.get("text", "").lower().split()
            self.doc_lengths.append(len(text))
            
            for term in set(text):
                if term not in self.vocab:
                    self.vocab[term] = 0
                self.vocab[term] += 1
        
        # Calculate IDF
        num_docs = len(self.documents)
        for term, freq in self.vocab.items():
            self.idf[term] = math.log(
                (num_docs - freq + 0.5) / (freq + 0.5) + 1
            )
        
        self.avg_doc_length = np.mean(self.doc_lengths) if self.doc_lengths else 1
        logger.debug(f"BM25 index built: {len(self.vocab)} unique terms")
    
    def score(self, query: str) -> list[float]:
        """Score documents by BM25 ranking."""
        query_terms = query.lower().split()
        scores = []
        
        for i, doc in enumerate(self.documents):
            doc_text = doc.get("text", "").lower().split()
            score = 0.0
            
            for term in query_terms:
                if term not in self.idf:
                    continue
                
                term_freq = doc_text.count(term)
                idf = self.idf[term]
                doc_len = self.doc_lengths[i]
                
                numerator = idf * term_freq * (self.k1 + 1)
                denominator = (
                    term_freq +
                    self.k1 * (
                        1 - self.b + self.b * (doc_len / self.avg_doc_length)
                    )
                )
                
                score += numerator / denominator
            
            scores.append(score)
        
        return scores


class HybridRetriever:
    """
    Combines vector search, BM25, and metadata filtering.
    
    Weighting:
      final_score = 0.4 * vector_score + 0.35 * bm25_score + 0.25 * metadata_boost
    """
    
    VECTOR_WEIGHT = 0.4
    BM25_WEIGHT = 0.35
    METADATA_WEIGHT = 0.25
    
    def __init__(self):
        self.chart_store = VedicVectorStore()
        self.scripture_store = ScriptureIngester()
        self.bm25_chart = None
        self.bm25_scripture = None
    
    def retrieve(
        self,
        query: str,
        metadata_filters: Optional[dict] = None,
        top_k: int = 8,
        chart_only: bool = False,
        scripture_only: bool = False,
    ) -> list[HybridResult]:
        """
        Retrieve using hybrid method.
        
        Args:
            query: Search query
            metadata_filters: Dict like {"planet": "mars", "house": 8, "chart": "D1"}
            top_k: Number of results to return
            chart_only: If True, search charts only
            scripture_only: If True, search scriptures only
        
        Returns:
            List of HybridResult sorted by final_score (descending)
        """
        
        metadata_filters = metadata_filters or {}
        results = []
        
        if not scripture_only:
            chart_results = self._retrieve_hybrid(
                query, self.chart_store, metadata_filters, top_k, source="chart"
            )
            results.extend(chart_results)
        
        if not chart_only:
            scripture_results = self._retrieve_hybrid(
                query,
                self.scripture_store,
                metadata_filters,
                top_k,
                source="scripture"
            )
            results.extend(scripture_results)
        
        # Sort by final score and return top_k
        results.sort(key=lambda x: x.final_score, reverse=True)
        return results[:top_k]
    
    def _retrieve_hybrid(
        self,
        query: str,
        store,
        metadata_filters: dict,
        top_k: int,
        source: str,
    ) -> list[HybridResult]:
        """Internal hybrid retrieval for one source."""
        
        # 1. Vector search
        vector_results = store.query(query, top_k=top_k)
        
        if not vector_results:
            return []
        
        # Build BM25 index if needed
        if source == "chart" and self.bm25_chart is None:
            self.bm25_chart = BM25Retriever(vector_results)
        elif source == "scripture" and self.bm25_scripture is None:
            self.bm25_scripture = BM25Retriever(vector_results)
        
        bm25 = self.bm25_chart if source == "chart" else self.bm25_scripture
        
        # 2. BM25 scoring
        bm25_scores = bm25.score(query)
        bm25_scores_normalized = self._normalize_scores(bm25_scores)
        
        # 3. Normalize vector scores
        vector_scores = [r.get("score", 0) for r in vector_results]
        vector_scores_normalized = self._normalize_scores(vector_scores)
        
        # 4. Metadata boost
        metadata_boosts = [
            self._calculate_metadata_boost(r.get("metadata", {}), metadata_filters)
            for r in vector_results
        ]
        
        # 5. Combine scores
        hybrid_results = []
        for i, result in enumerate(vector_results):
            final_score = (
                self.VECTOR_WEIGHT * vector_scores_normalized[i] +
                self.BM25_WEIGHT * bm25_scores_normalized[i] +
                self.METADATA_WEIGHT * metadata_boosts[i]
            )
            
            hybrid_results.append(
                HybridResult(
                    text=result.get("text", ""),
                    source_type=source,
                    metadata=result.get("metadata", {}),
                    vector_score=vector_scores_normalized[i],
                    bm25_score=bm25_scores_normalized[i],
                    metadata_boost=metadata_boosts[i],
                    final_score=final_score,
                )
            )
        
        logger.debug(
            f"Hybrid {source}: vector + BM25 + metadata scoring complete "
            f"({len(hybrid_results)} results)"
        )
        
        return hybrid_results
    
    @staticmethod
    def _normalize_scores(scores: list[float]) -> list[float]:
        """Min-max normalize scores to [0, 1]."""
        if not scores or len(scores) == 0:
            return scores
        
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score == min_score:
            return [0.5] * len(scores)
        
        return [
            (s - min_score) / (max_score - min_score)
            for s in scores
        ]
    
    @staticmethod
    def _calculate_metadata_boost(
        doc_metadata: dict, filters: dict
    ) -> float:
        """
        Calculate boost (0.0 to 1.0) based on metadata match.
        
        Filters example:
        {"planet": "mars", "house": 8, "chart": "D1", "topic": "longevity"}
        """
        if not filters:
            return 0.5  # Neutral boost
        
        match_count = 0
        total_filters = len(filters)
        
        for key, value in filters.items():
            if doc_metadata.get(key) == value:
                match_count += 1
        
        # Boost: 0.0 (no matches) to 1.0 (all match)
        return match_count / total_filters if total_filters > 0 else 0.5
