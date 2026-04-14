"""
src/evaluation/ragas_eval.py

RAGAS evaluation suite for VedicAstroLLM.

RAGAS measures 4 things:
  1. Faithfulness       — Does the answer stick to the retrieved context? (no hallucination)
  2. Answer Relevancy   — Is the answer relevant to the question? (no drift)
  3. Context Precision  — Are the retrieved chunks actually useful? (retrieval quality)
  4. Context Recall     — Did we retrieve ALL the chunks needed to answer? (coverage)

These 4 together give you a full picture of RAG health.

Free LLM for RAGAS: Use Gemini Flash (1500 req/day free) as the evaluator LLM.

Usage:
    evaluator = RagasEvaluator()
    results = evaluator.evaluate_from_file("data/processed/eval_dataset.json")
    evaluator.save_results(results, "logs/ragas_results.json")
"""

import json
import os
from pathlib import Path
from dataclasses import dataclass
from loguru import logger
from dotenv import load_dotenv

load_dotenv()


@dataclass
class EvalSample:
    """
    One RAGAS evaluation sample.
    
    You need to build a dataset of these manually (or semi-automatically).
    See: data/processed/eval_dataset.json for format.
    """
    question: str           # The user's question
    answer: str             # The LLM's generated answer
    contexts: list[str]     # The retrieved chunks used to generate the answer
    ground_truth: str       # The ideal/reference answer (you write this manually)


class RagasEvaluator:
    """
    Runs RAGAS evaluation on a dataset of EvalSamples.

    Evaluator LLM: Gemini Flash (free) or any OpenAI-compatible endpoint.
    """

    def __init__(self, evaluator_backend: str = None):
        self.backend = evaluator_backend or os.getenv("RAGAS_LLM_BACKEND", "gemini")

    def evaluate_from_file(self, dataset_path: str) -> dict:
        """Load eval dataset from JSON and run RAGAS."""
        with open(dataset_path) as f:
            raw = json.load(f)

        samples = [EvalSample(**s) for s in raw["samples"]]
        logger.info(f"Loaded {len(samples)} eval samples from {dataset_path}")
        return self.evaluate(samples)

    def evaluate(self, samples: list[EvalSample]) -> dict:
        """Run RAGAS on a list of EvalSamples."""
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        from langchain_huggingface import HuggingFaceEmbeddings

        eval_dict = {
            "question":   [s.question     for s in samples],
            "answer":     [s.answer       for s in samples],
            "contexts":   [s.contexts     for s in samples],
            "ground_truth":[s.ground_truth for s in samples],
        }

        dataset = Dataset.from_dict(eval_dict)
        evaluator_llm = self._get_evaluator_llm()
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

        logger.info("Running RAGAS evaluation...")
        results = evaluate(
            dataset=dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=evaluator_llm,
            embeddings=embeddings,
            raise_exceptions=False,
        )

        df = results.to_pandas()
        # Select only numeric columns for mean calculation
        numeric_cols = df.select_dtypes(include=['number']).columns
        scores = df[numeric_cols].mean().to_dict()
        logger.success(f"RAGAS Results: {scores}")
        return {
            "scores": scores,
            "per_sample": results.to_pandas().to_dict(orient="records"),
            "num_samples": len(samples),
        }

    def save_results(self, results: dict, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
        logger.success(f"RAGAS results saved to {path}")

    def _get_evaluator_llm(self):
        """Get the LLM used by RAGAS to run evaluations."""
        if self.backend == "gemini":
            return self._gemini_llm()
        elif self.backend == "groq":
            return self._groq_llm()
        else:
            raise ValueError(f"RAGAS backend '{self.backend}' not supported. Use 'gemini' or 'groq'.")

    @staticmethod
    def _gemini_llm():
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=os.getenv("GEMINI_API_KEY"),
            temperature=0,
        )

    @staticmethod
    def _groq_llm():
        from langchain_groq import ChatGroq
        return ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0,
        )


# ── Eval Dataset Builder (Semi-Automated) ────────────────────────────────────

class EvalDatasetBuilder:
    """
    Helps you build the evaluation dataset.
    
    Two modes:
      1. Manual: you write ground truths yourself (best quality)
      2. Auto:   use LLM to generate ground truths from your KB (faster, lower quality)
    
    Recommended: Start with 50 manual samples covering:
      - Planet interpretations (18 samples, 2 per planet)
      - House queries (12 samples)
      - Yoga queries (10 samples)
      - Dasha queries (10 samples)
    """

    SAMPLE_QUESTIONS = [
        # Planet queries
        "What does exalted Sun in the 10th house indicate?",
        "How does Saturn in 7th house affect marriage?",
        "What are the effects of Jupiter in 12th house?",
        "What does Moon in Scorpio indicate for emotions?",
        "How does debilitated Mars in Cancer affect the native?",

        # House queries
        "What does having no planets in the 7th house mean?",
        "What are the significations of the 8th house in Vedic astrology?",
        "How does the 5th house lord in the 9th house affect fortune?",

        # Yoga queries
        "What is Gaja Kesari yoga and what are its effects?",
        "Explain Viparita Raja yoga and when it gives results?",
        "What is Pancha Mahapurusha yoga?",

        # Dasha queries
        "What happens during Mercury Mahadasha for a Gemini ascendant?",
        "How does Jupiter Antardasha in Saturn Mahadasha manifest?",
        "What are the general effects of Rahu Mahadasha?",

        # Classical principle queries
        "What is the significance of Vargottama planets?",
        "How does Ashtakavarga scoring work in predictions?",
        "What is neecha bhanga raja yoga?",
    ]

    def create_template_dataset(self, output_path: str):
        """Create a template JSON file you can fill in manually."""
        samples = []
        for q in self.SAMPLE_QUESTIONS:
            samples.append({
                "question": q,
                "answer": "FILL_IN: Run through your RAG pipeline",
                "contexts": ["FILL_IN: The retrieved chunks"],
                "ground_truth": "FILL_IN: Write the ideal Jyotish answer here",
            })

        dataset = {"samples": samples, "total": len(samples)}
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(dataset, f, indent=2)

        logger.success(f"Template eval dataset created at {output_path}")
        logger.info("Fill in 'ground_truth' for each sample manually for best results.")
        return output_path

    def auto_generate_from_pipeline(
        self,
        pipeline,                          # VedicRAGPipeline instance
        questions: list[str] = None,
        output_path: str = "data/processed/eval_dataset.json",
    ):
        """
        Auto-generate answers using your pipeline, then you only need
        to fill in ground_truths manually.
        """
        questions = questions or self.SAMPLE_QUESTIONS[:10]
        samples = []

        for q in questions:
            logger.info(f"Generating answer for: {q[:60]}...")
            result = pipeline.query(q)
            samples.append({
                "question": q,
                "answer": result["answer"],
                "contexts": [c["text"] for c in result["retrieved_chunks"]],
                "ground_truth": "TODO: Fill in manually",
            })

        dataset = {"samples": samples, "total": len(samples)}
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(dataset, f, indent=2)

        logger.success(f"Auto-generated eval dataset saved to {output_path}")
        logger.warning("Remember to fill in 'ground_truth' for each sample!")
        return output_path
