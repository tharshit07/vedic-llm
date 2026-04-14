"""
src/api/main.py

FastAPI backend for VedicAstroLLM.

Routes:
  POST /parse-chart      — parse birth details → chart JSON
  POST /query-chart      — question + chart → chart-grounded answer
  POST /query-scriptures — question → scripture-grounded answer
  POST /fusion-query     — question + chart → fused chart+scripture answer
  GET  /health           — health check
  GET  /stats            — DB stats

Run:
  uvicorn src.api.main:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
from loguru import logger
import traceback

from src.parser.chart_parser import VedicChartParser, NatalChart
from src.chunker.chart_chunker import NatalChartChunker
from src.vectordb.chroma_store import VedicVectorStore
from src.retrieval.scripture_ingest import ScriptureIngester
from src.retrieval.fusion_retriever import FusionRetriever, FusedResult
from src.llm.llm_client import LLMClient

print("LLM CLIENT FILE:", LLMClient.__module__)

import yaml
from pathlib import Path

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="VedicAstroLLM API",
    description="Multilingual Vedic Astrology RAG backend",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Shared singletons (loaded once at startup) ────────────────────────────────

_parser   = VedicChartParser()
_chunker  = NatalChartChunker()
_store    = VedicVectorStore()
_scripts  = ScriptureIngester()
_fusion   = FusionRetriever()
_llm      = LLMClient()

def _load_prompts() -> dict:
    with open("configs/prompts.yaml") as f:
        return yaml.safe_load(f)

_prompts = _load_prompts()


# ── Request / Response Models ─────────────────────────────────────────────────

class ParseChartRequest(BaseModel):
    name: str
    year: int
    month: int = Field(..., ge=1, le=12)
    day: int   = Field(..., ge=1, le=31)
    hour: int  = Field(..., ge=0, le=23)
    minute: int = Field(..., ge=0, le=59)
    city: str
    nation: str = "IN"

class QueryChartRequest(BaseModel):
    question: str
    chart_name: str                       # must match a previously parsed chart
    house: Optional[int] = None
    planet: Optional[str] = None
    top_k: int = 6

class QueryScripturesRequest(BaseModel):
    question: str
    topic: Optional[str] = None          # yoga | dasha | marriage | etc.
    language: Optional[str] = None       # english | sanskrit_hindi
    top_k: int = 5

class FusionQueryRequest(BaseModel):
    question: str
    chart_name: Optional[str] = None
    topic_hint: Optional[str] = None
    top_k: int = 8

class EvidenceCard(BaseModel):
    text: str
    source_type: str
    metadata: dict
    score: float
    rrf_score: float = 0.0

class ChartQueryResponse(BaseModel):
    question: str
    answer: str
    evidence: list[EvidenceCard]

class FusionQueryResponse(BaseModel):
    question: str
    answer: str
    chart_evidence: list[EvidenceCard]
    scripture_evidence: list[EvidenceCard]
    total_evidence: int


# ── Helper ────────────────────────────────────────────────────────────────────

def _results_to_evidence(results: list[FusedResult]) -> list[EvidenceCard]:
    return [
        EvidenceCard(
            text=r.text,
            source_type=r.source_type,
            metadata=r.metadata,
            score=r.score,
            rrf_score=r.rrf_score,
        )
        for r in results
    ]

def _generate_answer(prompt: str) -> str:
    try:
        return _llm.complete(prompt)
    except Exception as e:
        logger.error(f"LLM error: {e}")
        raise HTTPException(status_code=503, detail=f"LLM backend error: {str(e)}")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "version": "1.0.0"}


@app.get("/stats")
def stats():
    chart_stats    = _store.collection_stats()
    scripture_stats = _scripts.stats()
    return {
        "chart_chunks": chart_stats["total_chunks"],
        "scripture_chunks": scripture_stats["total_scripture_chunks"],
    }


@app.post("/parse-chart")
def parse_chart(req: ParseChartRequest):
    """
    Parse birth details → calculate Vedic natal chart → index into ChromaDB.
    Returns structured chart data + detected yogas.
    """
    try:
        chart = _parser.parse(
            name=req.name,
            year=req.year, month=req.month, day=req.day,
            hour=req.hour, minute=req.minute,
            city=req.city, nation=req.nation,
        )
        # Auto-index chart chunks
        chunks = _chunker.chunk_all(chart)
        _store.add_chunks(chunks)
        logger.success(f"Chart parsed & indexed: {req.name} ({len(chunks)} chunks)")

        return {
            "name":       chart.name,
            "lagna":      chart.lagna_sign,
            "birth_date": chart.birth_date,
            "birth_time": chart.birth_time,
            "birth_place": chart.birth_place,
            "planets": {
                k: {
                    "sign": v.sign, "house": v.house,
                    "dignity": v.dignity, "nakshatra": v.nakshatra,
                    "pada": v.pada, "is_retrograde": v.is_retrograde,
                }
                for k, v in chart.planets.items()
            },
            "yogas": chart.yogas,
            "chunks_indexed": len(chunks),
        }
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/query-chart", response_model=ChartQueryResponse)
def query_chart(req: QueryChartRequest):
    """
    Question + chart name → retrieve chart chunks → LLM answer.
    Grounded purely in chart data.
    """
    results = _fusion.retrieve_chart_only(
        query=req.question,
        chart_name=req.chart_name,
        top_k=req.top_k,
    )

    context = _fusion.context_string(results)
    prompt  = _prompts["rag_prompt"].format(
        system_prompt=_prompts["system_prompt"],
        context=context,
        chart_context=f"Chart: {req.chart_name}",
        question=req.question,
    )
    answer = _generate_answer(prompt)

    return ChartQueryResponse(
        question=req.question,
        answer=answer,
        evidence=_results_to_evidence(results),
    )


@app.post("/query-scriptures", response_model=ChartQueryResponse)
def query_scriptures(req: QueryScripturesRequest):
    """
    Question → retrieve scripture chunks → LLM answer grounded in classical texts.
    """
    results = _fusion.retrieve_scripture_only(
        query=req.question,
        top_k=req.top_k,
        topic=req.topic,
    )

    context = _fusion.context_string(results)
    prompt  = _prompts["rag_prompt"].format(
        system_prompt=_prompts["system_prompt"],
        context=context,
        chart_context="No chart provided — scripture-only query.",
        question=req.question,
    )
    answer = _generate_answer(prompt)

    return ChartQueryResponse(
        question=req.question,
        answer=answer,
        evidence=_results_to_evidence(results),
    )


@app.post("/fusion-query", response_model=FusionQueryResponse)
def fusion_query(req: FusionQueryRequest):
    """
    The flagship endpoint.
    Fuses chart + scripture retrieval via RRF, then synthesizes with LLM.
    Returns separate chart_evidence and scripture_evidence cards for the frontend.
    """
    fused = _fusion.retrieve(
        query=req.question,
        chart_name=req.chart_name,
        top_k=req.top_k,
        topic_hint=req.topic_hint,
    )

    chart_ev     = [r for r in fused if r.source_type == "chart"]
    scripture_ev = [r for r in fused if r.source_type == "scripture"]
    context      = _fusion.context_string(fused)

    prompt = _prompts["rag_prompt"].format(
        system_prompt=_prompts["system_prompt"],
        context=context,
        chart_context=(
            f"Chart: {req.chart_name}" if req.chart_name
            else "No chart — knowledge base query."
        ),
        question=req.question,
    )
    answer = _generate_answer(prompt)

    return FusionQueryResponse(
        question=req.question,
        answer=answer,
        chart_evidence=_results_to_evidence(chart_ev),
        scripture_evidence=_results_to_evidence(scripture_ev),
        total_evidence=len(fused),
    )
   