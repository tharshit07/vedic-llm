"""
src/rag/pipeline.py

The main VedicRAGPipeline — ties together retrieval + LLM generation.
"""

import yaml
from pathlib import Path
from loguru import logger
from src.vectordb.chroma_store import VedicVectorStore
from src.llm.llm_client import LLMClient
from src.parser.chart_parser import NatalChart
import json


PROMPTS_PATH = Path("configs/prompts.yaml")


class VedicRAGPipeline:
    """
    Main entry point for querying the Vedic Astrology RAG system.

    Usage:
        pipeline = VedicRAGPipeline()

        # General knowledge query
        answer = pipeline.query("What does Gaja Kesari yoga indicate?")

        # Chart-specific query
        chart = parser.load("data/charts/harshit.json")
        answer = pipeline.query_with_chart(
            "What does my 10th house indicate for career?",
            chart=chart,
            house=10
        )
    """

    def __init__(self):
        self.store  = VedicVectorStore()
        self.llm    = LLMClient()
        self.prompts = self._load_prompts()
        logger.info("VedicRAGPipeline ready.")

    def query(
        self,
        question: str,
        top_k: int = 6,
        chunk_type: str = None,
    ) -> dict:
        """Pure knowledge-base query (no chart context)."""
        chunks = self.store.query(question, top_k=top_k, chunk_type=chunk_type)
        context = self._format_context(chunks)

        prompt = self.prompts["rag_prompt"].format(
            system_prompt=self.prompts["system_prompt"],
            context=context,
            chart_context="No chart provided.",
            question=question,
        )

        answer = self.llm.complete(prompt)
        return {
            "question": question,
            "answer": answer,
            "retrieved_chunks": chunks,
            "context_used": context,
        }

    def query_with_chart(
        self,
        question: str,
        chart: NatalChart,
        top_k: int = 6,
        chunk_type: str = None,
        house: int = None,
        planet: str = None,
    ) -> dict:
        """Chart-aware query — retrieves both knowledge + chart chunks."""
        # Retrieve relevant knowledge chunks
        kb_chunks = self.store.query(
            question, top_k=top_k // 2,
            chunk_type="prose" if not chunk_type else chunk_type
        )

        # Retrieve relevant chart chunks for this specific chart
        chart_chunks = self.store.query(
            question, top_k=top_k // 2,
            chunk_type=chunk_type,
            house=house, planet=planet,
        )
        # Filter to this chart only
        chart_chunks = [
            c for c in chart_chunks
            if c["metadata"].get("chart_name") == chart.name
        ]

        all_chunks = kb_chunks + chart_chunks
        context = self._format_context(kb_chunks)
        chart_context = self._format_context(chart_chunks) or self._chart_summary(chart)

        prompt = self.prompts["rag_prompt"].format(
            system_prompt=self.prompts["system_prompt"],
            context=context,
            chart_context=chart_context,
            question=question,
        )

        answer = self.llm.complete(prompt)
        return {
            "question": question,
            "answer": answer,
            "retrieved_chunks": all_chunks,
        }

    def generate_chart_overview(self, chart: NatalChart) -> str:
        """Generate a full chart reading overview."""
        prompt = self.prompts["chart_summary_prompt"].format(
            system_prompt=self.prompts["system_prompt"],
            chart_json=json.dumps(self._chart_to_summary_dict(chart), indent=2),
        )
        return self.llm.complete(prompt)

    def detect_yogas(self, chart: NatalChart) -> str:
        """Ask the LLM to do yoga analysis."""
        placements = self._chart_to_placements_text(chart)
        prompt = self.prompts["yoga_detection_prompt"].format(
            system_prompt=self.prompts["system_prompt"],
            chart_placements=placements,
        )
        return self.llm.complete(prompt)

    # ── Private Helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _format_context(chunks: list[dict]) -> str:
        if not chunks:
            return "No relevant context found."
        parts = []
        for i, c in enumerate(chunks, 1):
            score = c.get("score", 0)
            parts.append(f"[Context {i} | Score: {score:.2f} | Source: {c['metadata'].get('source','')}]\n{c['text']}")
        return "\n\n---\n\n".join(parts)

    @staticmethod
    def _chart_summary(chart: NatalChart) -> str:
        lines = [f"Lagna: {chart.lagna_sign} | Born: {chart.birth_date} {chart.birth_time} | {chart.birth_place}"]
        for pname, p in chart.planets.items():
            lines.append(f"  {pname.capitalize()}: {p.sign}, {p.house}th house, {p.dignity}")
        return "\n".join(lines)

    @staticmethod
    def _chart_to_summary_dict(chart: NatalChart) -> dict:
        return {
            "lagna": chart.lagna_sign,
            "birth": f"{chart.birth_date} {chart.birth_time} {chart.birth_place}",
            "planets": {
                k: {"sign": v.sign, "house": v.house, "dignity": v.dignity, "nakshatra": v.nakshatra}
                for k, v in chart.planets.items()
            },
            "yogas": [y["name"] for y in chart.yogas if y["present"]],
            "dasha": chart.dasha_info,
        }

    @staticmethod
    def _chart_to_placements_text(chart: NatalChart) -> str:
        lines = [f"Lagna: {chart.lagna_sign} ({chart.lagna_degree}°)"]
        for pname, p in chart.planets.items():
            lines.append(
                f"{pname.capitalize()}: {p.sign}, {p.house}th house, {p.degree}°, {p.dignity}"
                + (" [R]" if p.is_retrograde else "")
            )
        return "\n".join(lines)

    @staticmethod
    def _load_prompts() -> dict:
        with open(PROMPTS_PATH) as f:
            return yaml.safe_load(f)
