import os
import time
from collections import deque
from groq import Groq
from loguru import logger


class RateLimiter:
    """
    Enforces Groq API rate limits:
    - 30 calls/min
    - 12,000 tokens/min (input + output)
    """
    
    def __init__(self, calls_per_min: int = 30, tokens_per_min: int = 12000):
        self.calls_per_min = calls_per_min
        self.tokens_per_min = tokens_per_min
        
        self.call_history = deque()  # (timestamp, tokens_used)
        self.start_time = time.time()
    
    def wait_if_needed(self, estimated_tokens: int = 500):
        """
        Check rate limits before making a call.
        If limits would be exceeded, sleep until we're safe.
        
        Args:
            estimated_tokens: Rough estimate of tokens for this call
        """
        now = time.time()
        one_min_ago = now - 60
        
        # Remove calls older than 1 minute
        while self.call_history and self.call_history[0][0] < one_min_ago:
            self.call_history.popleft()
        
        # Check call count
        if len(self.call_history) >= self.calls_per_min:
            oldest_call_time = self.call_history[0][0]
            wait_time = 60 - (now - oldest_call_time)
            if wait_time > 0:
                logger.warning(
                    f"Rate limit: {len(self.call_history)}/{self.calls_per_min} calls/min. "
                    f"Waiting {wait_time:.1f}s..."
                )
                time.sleep(wait_time)
                now = time.time()
        
        # Check token count
        tokens_in_minute = sum(tokens for _, tokens in self.call_history)
        if tokens_in_minute + estimated_tokens > self.tokens_per_min:
            oldest_call_time = self.call_history[0][0]
            wait_time = 60 - (now - oldest_call_time)
            if wait_time > 0:
                logger.warning(
                    f"Token limit: {tokens_in_minute}/{self.tokens_per_min} tokens/min. "
                    f"Waiting {wait_time:.1f}s..."
                )
                time.sleep(wait_time)
    
    def record_call(self, tokens_used: int):
        """Record a successful API call."""
        self.call_history.append((time.time(), tokens_used))
        logger.debug(
            f"API call recorded: {tokens_used} tokens. "
            f"Min usage: {sum(t for _, t in self.call_history)}/{self.tokens_per_min} tokens"
        )


class LLMClient:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set")

        self.client = Groq(api_key=api_key)
        self.model = os.getenv(
            "GROQ_MODEL",
            "llama-3.3-70b-versatile"
        )
        self.rate_limiter = RateLimiter(calls_per_min=30, tokens_per_min=12000)
        self.total_tokens_used = 0
    
    def estimate_tokens(self, text: str) -> int:
        """Rough token estimation (1 token ≈ 4 chars for English)."""
        return max(1, len(text) // 4)

    def complete(self, prompt: str) -> str:
        # Estimate tokens for rate limiting
        estimated_tokens = self.estimate_tokens(prompt) + 500  # +500 for response estimate
        
        # Check rate limits and wait if needed
        self.rate_limiter.wait_if_needed(estimated_tokens)
        
        logger.debug(f"Calling Groq API with model: {self.model}")
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert Vedic astrology AI assistant. "
                        "Use only provided chart and scripture evidence. "
                        "Focus on measurable life outcomes and avoid generic fluff."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt
                },
            ],
            temperature=0.35,
        )

        # Record actual token usage
        usage = response.usage
        actual_tokens = usage.prompt_tokens + usage.completion_tokens
        self.rate_limiter.record_call(actual_tokens)
        self.total_tokens_used += actual_tokens
        
        logger.info(
            f"API call complete: {usage.prompt_tokens} prompt + "
            f"{usage.completion_tokens} completion tokens. "
            f"Total session tokens: {self.total_tokens_used}"
        )

        return response.choices[0].message.content