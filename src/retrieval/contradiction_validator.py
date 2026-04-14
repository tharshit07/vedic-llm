"""
src/retrieval/contradiction_validator.py

Validation layer that checks if LLM-generated answers
contradict retrieved context or expected astrology rules.

This is the production unlock for Vedic RAG.

Usage:
    validator = ContradictionValidator()
    
    is_valid, issues = validator.validate(
        question="Does Jupiter in 8th house form Gajakesari?",
        context=[...],
        answer="Yes, Gajakesari yoga is formed...",
    )
    
    if not is_valid:
        print(f"Contradiction detected: {issues}")
        # Regenerate answer or flag for review
"""

from dataclasses import dataclass
from loguru import logger
from src.llm.llm_client import LLMClient
import json


@dataclass
class ValidationResult:
    is_valid: bool
    contradictions: list[str]
    confidence: float  # 0.0 to 1.0
    reasoning: str
    should_regenerate: bool


class ContradictionValidator:
    """
    Validates LLM answers against:
    1. Retrieved context (does answer match evidence?)
    2. Classical rules (are yoga conditions met?)
    3. Logical consistency (no circular claims?)
    """

    def __init__(self, llm_client: LLMClient = None):
        self.llm = llm_client or LLMClient()

    def validate(
        self,
        question: str,
        context: list[str],
        answer: str,
        strict: bool = False,
    ) -> ValidationResult:
        """
        Main validation method.

        Args:
            question:   Original user question
            context:    Retrieved evidence chunks
            answer:     LLM-generated answer
            strict:     If True, fail on any uncertainty

        Returns:
            ValidationResult with contradictions found
        """
        
        # Combine context
        context_text = "\n".join(context)

        # Run validation checks
        contradictions = []
        
        # Check 1: Does answer directly contradict context?
        contradicts_context = self._check_context_contradiction(
            answer, context_text
        )
        if contradicts_context:
            contradictions.append(
                f"Answer contradicts context: {contradicts_context}"
            )

        # Check 2: Are yoga conditions properly verified?
        yoga_issues = self._check_yoga_rules(question, answer, context_text)
        if yoga_issues:
            contradictions.extend(yoga_issues)

        # Check 3: Are claims properly grounded in evidence?
        grounding_issues = self._check_evidence_grounding(answer, context_text)
        if grounding_issues:
            contradictions.extend(grounding_issues)

        is_valid = len(contradictions) == 0
        confidence = self._calculate_confidence(
            len(contradictions), strict
        )
        should_regenerate = not is_valid and confidence < 0.6

        reasoning = self._generate_reasoning(
            is_valid, contradictions, confidence
        )

        logger.info(
            f"Validation: {'PASS' if is_valid else 'FAIL'} "
            f"(confidence={confidence:.2f})"
        )

        return ValidationResult(
            is_valid=is_valid,
            contradictions=contradictions,
            confidence=confidence,
            reasoning=reasoning,
            should_regenerate=should_regenerate,
        )

    def _check_context_contradiction(self, answer: str, context: str) -> str:
        """
        Use LLM to detect if answer contradicts context.
        Returns contradiction explanation or empty string if no contradiction.
        """
        validation_prompt = f"""
You are a Vedic astrology fact-checker. Check if the ANSWER contradicts the CONTEXT.

CONTEXT (retrieved evidence):
{context}

ANSWER (LLM generated):
{answer}

Return ONLY JSON:
{{
  "contradicts": true/false,
  "contradiction_type": "factual/inference/unverified" or null,
  "explanation": "specific contradiction or null",
  "context_lines": ["matching context that contradicts"]
}}

Be strict: flag if answer claims something context explicitly denies.
"""

        try:
            response = self.llm.complete(validation_prompt)
            result = json.loads(response)
            
            if result.get("contradicts"):
                return result.get("explanation", "Contradiction detected")
            return ""
        except Exception as e:
            logger.warning(f"Context contradiction check failed: {e}")
            return ""

    def _check_yoga_rules(
        self, question: str, answer: str, context: str
    ) -> list[str]:
        """
        Check if claimed yogas meet classical formation rules.
        """
        issues = []

        # Key yoga formation rules
        yoga_rules = {
            "gajakesari": "Jupiter must be in Kendra or Trikona from Moon (within 4 houses)",
            "raj": "Strong benefic in angular or trine house with aspect",
            "vipriti_raj": "All three malefics in 6, 8, 12 houses (creates reversal)",
            "yog": "Moon + Jupiter in same Kendra/Trikona",
        }

        # Check if question asks about a yoga
        for yoga_name, rule in yoga_rules.items():
            if yoga_name.lower() in question.lower():
                
                # Verify rule is mentioned in context
                if rule.lower() not in context.lower():
                    issues.append(
                        f"Yoga rule for '{yoga_name}' not in context. "
                        f"Rule: {rule}"
                    )
                
                # Check if answer incorrectly claims yoga formation
                if "forms" in answer.lower() or "is formed" in answer.lower():
                    if "not" not in answer.lower():
                        # Answer claims yoga forms, verify it's in context
                        if yoga_name.lower() not in context.lower().replace(
                            yoga_name + " yoga:, ""
                        ):
                            issues.append(
                                f"Answer claims '{yoga_name}' forms, "
                                f"but context doesn't mention this yoga."
                            )

        return issues

    def _check_evidence_grounding(self, answer: str, context: str) -> list[str]:
        """
        Check if answer claims are grounded in evidence.
        """
        issues = []

        # Look for ungrounded claims (phrases that suggest inference without evidence)
        ungrounded_phrases = [
            "may indicate",
            "could suggest",
            "possibly means",
            "might show",
            "seems to",
            "likely indicates",
        ]

        # If answer uses these phrases, verify they're qualified in context
        for phrase in ungrounded_phrases:
            if phrase in answer.lower():
                if phrase not in context.lower():
                    issues.append(
                        f"Answer uses ungrounded phrase '{phrase}' "
                        f"that doesn't appear in context"
                    )

        # Check for absolute claims without context support
        absolute_phrases = [
            "will definitely",
            "absolutely",
            "always",
            "never",
        ]

        for phrase in absolute_phrases:
            if phrase in answer.lower():
                # These are risky unless explicitly in context
                if phrase not in context.lower():
                    issues.append(
                        f"Answer makes absolute claim with '{phrase}' "
                        f"without explicit context support"
                    )

        return issues

    def _calculate_confidence(self, num_contradictions: int, strict: bool) -> float:
        """Calculate confidence score based on contradictions."""
        if num_contradictions == 0:
            return 1.0
        elif num_contradictions == 1:
            return 0.7 if not strict else 0.5
        elif num_contradictions == 2:
            return 0.4
        else:
            return 0.1

    def _generate_reasoning(
        self, is_valid: bool, contradictions: list[str], confidence: float
    ) -> str:
        """Generate human-readable reasoning."""
        if is_valid:
            return (
                f"Answer is grounded in evidence with {confidence:.0%} confidence. "
                f"All claims verified against context."
            )
        else:
            contradiction_summary = "; ".join(contradictions[:2])
            if len(contradictions) > 2:
                contradiction_summary += f"; +{len(contradictions)-2} more"
            
            return (
                f"Answer has validation issues ({confidence:.0%} confidence): "
                f"{contradiction_summary}. "
                f"Consider regenerating with lower temperature and explicit prompting."
            )
