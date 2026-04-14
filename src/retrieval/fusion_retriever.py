"""
src/retrieval/fusion_retriever.py

Fusion retrieval: merges chart chunks + scripture chunks,
then reranks using Reciprocal Rank Fusion (RRF).

RRF is a parameter-free fusion method that consistently outperforms
weighted sum approaches. Formula: score(d) = Σ 1/(k + rank_i(d))
where k=60 is the RRF constant.

Dynamic top_k: Analyzes query complexity to determine retrieval depth:
  - Simple: "Moon in 4th" → top_k=4
  - Complex: "Saturn Venus Rahu in D9 10th during Jupiter AD" → top_k=10

Usage:
    retriever = FusionRetriever()
    results = retriever.retrieve(
        query="What does exalted Jupiter in 9th house mean?",
        chart_name="Harshit",
        top_k=None,  # Auto-detect complexity
    )
"""

from dataclasses import dataclass
from loguru import logger
from src.vectordb.chroma_store import VedicVectorStore
from src.retrieval.scripture_ingest import ScriptureIngester


RRF_K = 60  # RRF constant — higher = more lenient to low-ranked docs

# Query complexity keywords
COMPLEX_KEYWORDS = {
    # Multi-chart references
    'D9', 'D10', 'D20', 'divisional', 'navamsa', 'dashamsha',
    # Multi-planet patterns
    'conjunction', 'aspect', 'yoga', 'dasha', 'mahadasha', 'antardasha',
    # Time periods
    'transit', 'progression', 'return', 'period', 'phase',
    # Relationships
    'synastry', 'composite', 'compatibility', 'combined',
    # Advanced concepts
    'vimshottari', 'nakshatra', 'pada', 'dignities', 'exaltation',
    'debilitation', 'retrograde', 'combustion'
}

SIMPLE_KEYWORDS = {
    'house', 'planet', 'sign', 'moon', 'sun', 'mercury', 'venus',
    'mars', 'jupiter', 'saturn', 'rahu', 'ketu', 'mean', 'true'
}


def detect_query_complexity(query: str) -> int:
    """
    Detect query complexity and return recommended top_k.
    
    Simple queries (single planet/house): top_k=4
    Complex queries (multi-planet, divisional, dasha): top_k=10
    """
    query_lower = query.lower()
    
    # Count complex keywords
    complex_count = sum(1 for kw in COMPLEX_KEYWORDS if kw in query_lower)
    
    if complex_count >= 2:
        recommended_k = 10
        complexity = "high"
    elif complex_count == 1:
        recommended_k = 7
        complexity = "medium"
    else:
        recommended_k = 4
        complexity = "simple"
    
    logger.debug(f"Query complexity: {complexity} (top_k={recommended_k})")
    return recommended_k


@dataclass
class FusedResult:
    text: str
    source_type: str          # "chart" | "scripture"
    metadata: dict
    score: float              # original retrieval score
    rrf_score: float = 0.0    # post-fusion score
    rank: int = 0


class FusionRetriever:
    """
    Retrieves from both chart and scripture collections,
    then fuses and reranks using RRF.

    Architecture:
      Query → [chart_store.query(), scripture_store.query()]
           → RRF merge
           → top_k final results
    """

    def __init__(self):
        self.chart_store     = VedicVectorStore()
        self.scripture_store = ScriptureIngester()

    def retrieve(
    self,
    query: str,
    chart_name: str = None,
    top_k: int = None,
    score_threshold: float = None,
    topic_hint: str = None,
    auto_complexity: bool = True,
    ) -> list[FusedResult]:
        """
        Main fusion retrieval method with dynamic top_k.

        Args:
            query:              Natural language question
            chart_name:         If provided, filter chart results to this chart only
            top_k:              Final number of results to return after fusion.
                               If None and auto_complexity=True, auto-detect complexity.
            score_threshold:    Minimum similarity to include
            topic_hint:         Optional topic filter for scripture retrieval
                               (e.g. "yoga", "dasha", "marriage")
            auto_complexity:    Auto-detect query complexity for optimal top_k
        """

        # Auto-detect top_k if not provided
        if top_k is None and auto_complexity:
            top_k = detect_query_complexity(query)
        elif top_k is None:
            top_k = 8  # Default fallback

        chart_k = max(3, top_k // 2)
        scripture_k = max(3, top_k - chart_k)
        
        # ── Parallel retrieval ────────────────────────────────────────────
        chart_raw = self.chart_store.query(
            question=query,
            top_k=chart_k,
            score_threshold=score_threshold,
        )
        # Filter to specific chart if provided
        if chart_name:
            chart_raw = [
                r for r in chart_raw
                if r["metadata"].get("chart_name") == chart_name
            ]

        expanded_query = self._expand_scripture_query(query)

        scripture_raw = self.scripture_store.query(
            expanded_query,
            top_k=scripture_k,
            score_threshold=score_threshold,
            topic=None,
        )

        logger.debug(
            f"Fusion: {len(chart_raw)} chart chunks + "
            f"{len(scripture_raw)} scripture chunks (top_k={top_k})"
        )

        # ── Convert to FusedResult ────────────────────────────────────────
        chart_results = [
            FusedResult(
                text=r["text"],
                source_type="chart",
                metadata=r["metadata"],
                score=r["score"],
            )
            for r in chart_raw
        ]
        scripture_results = [
            FusedResult(
                text=r["text"],
                source_type="scripture",
                metadata=r["metadata"],
                score=r["score"],
            )
            for r in scripture_raw
        ]

        # ── RRF Fusion ────────────────────────────────────────────────────
        fused = self._rrf_merge(chart_results, scripture_results, top_k=top_k)

        logger.debug(f"Fusion output: {len(fused)} results")
        return fused

    def retrieve_scripture_only(
        self,
        query: str,
        top_k: int = 6,
        topic: str = None,
    ) -> list[FusedResult]:
        """Scripture-only retrieval (for /query-scriptures endpoint)."""
        raw = self.scripture_store.query(query, top_k=top_k, topic=topic)
        return [
            FusedResult(
                text=r["text"],
                source_type="scripture",
                metadata=r["metadata"],
                score=r["score"],
            )
            for r in raw
        ]

    def retrieve_chart_only(
        self,
        query: str,
        chart_name: str = None,
        top_k: int = 6,
    ) -> list[FusedResult]:
        """Chart-only retrieval (for /query-chart endpoint)."""
        raw = self.chart_store.query(query, top_k=top_k)
        results = [
            FusedResult(
                text=r["text"],
                source_type="chart",
                metadata=r["metadata"],
                score=r["score"],
            )
            for r in raw
        ]
        if chart_name:
            results = [r for r in results if r.metadata.get("chart_name") == chart_name]
        return results

    # ── RRF Implementation ────────────────────────────────────────────────────

    @staticmethod
    def _rrf_merge(
        list_a: list[FusedResult],
        list_b: list[FusedResult],
        top_k: int = 8,
    ) -> list[FusedResult]:
        """
        Reciprocal Rank Fusion.
        Each list contributes 1/(k + rank) to a doc's final score.
        """
        scores: dict[str, float] = {}
        all_results: dict[str, FusedResult] = {}

        def _key(r: FusedResult) -> str:
            # Use first 80 chars as dedup key
            return r.text[:80].strip()

        for rank, result in enumerate(list_a):
            key = _key(result)
            scores[key]      = scores.get(key, 0) + 1.0 / (RRF_K + rank + 1)
            all_results[key] = result

        for rank, result in enumerate(list_b):
            key = _key(result)
            scores[key]      = scores.get(key, 0) + 1.0 / (RRF_K + rank + 1)
            all_results[key] = result

        # Sort by RRF score descending
        sorted_keys = sorted(scores, key=lambda k: scores[k], reverse=True)

        fused = []
        for i, key in enumerate(sorted_keys[:top_k]):
            r = all_results[key]
            r.rrf_score = round(scores[key], 6)
            r.rank      = i + 1
            fused.append(r)

        return fused

    def context_string(self, results: list[FusedResult]) -> str:
        """Format fused results into a prompt-ready context string."""
        if not results:
            return "No relevant context found."
        parts = []
        for r in results:
            source_label = (
                f"[Chart: {r.metadata.get('chart_name', 'N/A')} | "
                f"Type: {r.metadata.get('chunk_type', r.source_type)}]"
                if r.source_type == "chart"
                else f"[Scripture: {r.metadata.get('book', 'N/A')} | "
                     f"p.{r.metadata.get('page', '?')} | "
                     f"Lang: {r.metadata.get('language', '?')}]"
            )
            parts.append(f"{source_label}\n{r.text}")
        return "\n\n---\n\n".join(parts)

    def _expand_scripture_query(self, query: str) -> str:
        expansions = {
            "career": "karma bhava दशम कर्मस्थान profession authority rajyoga",
            "marriage": "vivah विवाह kalatra spouse सप्तम",
            "wealth": "dhana धन लाभ gains income wealth",
        }

        expanded = query
        lower_q = query.lower()

        for key, extra in expansions.items():
            if key in lower_q:
                expanded += " " + extra

        return expanded