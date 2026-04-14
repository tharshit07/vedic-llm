#!/usr/bin/env python3
"""
Quick RAGAS evaluation runner.

Run with:
  python src/evaluation/run_ragas.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.evaluation.ragas_eval import RagasEvaluator

if __name__ == "__main__":
    try:
        evaluator = RagasEvaluator(evaluator_backend="groq")
        results = evaluator.evaluate_from_file("data/processed/eval_dataset.json")
        evaluator.save_results(results, "logs/ragas_results.json")
        
        print("\n" + "="*80)
        print("✅ RAGAS Evaluation Complete!")
        print("="*80)
        print(f"Scores: {results['scores']}")
        print(f"Results saved to: logs/ragas_results.json")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
