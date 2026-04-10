"""Sentiment Analysis Agent for F1 commentary

Handles sentiment classification for English and Arabic text
"""

from typing import List, Dict, Any, Optional
import numpy as np

from .base_agent import BaseAgent
from ..utils.types import Query, Response, Evidence, AgentType, Claim


class SentimentAgent(BaseAgent):
    """Sentiment analysis agent with bilingual support (English/Arabic)"""

    def __init__(self, model: str = "gpt-4-turbo", **kwargs):
        super().__init__(AgentType.SENTIMENT, model=model, **kwargs)

        # Dialect-aware lexicons
        self.arabic_lexicons = {
            "gulf": {
                "positive": ["wayed zein", "mabrook", "masha'allah"],
                "negative": ["mub zein", "za'lan"],
            },
            "egyptian": {
                "positive": ["tohfa", "gameela", "tamam"],
                "negative": ["wehesh", "mish kwayes"],
            },
        }

    def process(self, query: Query, context: Optional[Dict[str, Any]] = None) -> Response:
        """Process sentiment analysis query"""

        start_time = __import__('time').time()

        # Retrieve evidence (optional for sentiment)
        evidence = self.retrieve_evidence(query)

        # Determine language-specific prompting
        if query.language == "ar":
            system_prompt = """أنت خبير في تحليل المشاعر للتعليقات الرياضية.
حلل المشاعر في النص وحدد: إيجابي، محايد، أو سلبي.
قدم تفسيراً قصيراً للتصنيف."""

            user_prompt = f"""النص: {query.text}

صنف المشاعر (إيجابي/محايد/سلبي) ووضح السبب."""

        else:
            system_prompt = """You are an expert at analyzing sentiment in sports commentary.
Classify the sentiment as positive, neutral, or negative.
Provide a brief explanation for your classification."""

            user_prompt = f"""Text: {query.text}

Classify the sentiment (positive/neutral/negative) and explain why."""

        # Call LLM
        response_text, tokens = self.call_llm(
            user_prompt,
            system_prompt=system_prompt,
            max_tokens=200,
        )

        # Extract sentiment class and confidence
        sentiment_class, confidence = self._parse_sentiment_response(response_text)

        # Extract claims for verification
        claims = self.extract_claims(response_text)

        latency = __import__('time').time() - start_time

        return Response(
            query_id=query.id,
            text=response_text,
            agent_type=self.agent_type,
            confidence=confidence,
            evidence=evidence,
            claims=claims,
            latency=latency,
            tokens_consumed=tokens,
            metadata={
                "sentiment_class": sentiment_class,
                "query_text": query.text,
                "language": query.language,
            }
        )

    def retrieve_evidence(self, query: Query) -> List[Evidence]:
        """Retrieve evidence (minimal for sentiment tasks)"""
        # Sentiment analysis typically doesn't need evidence retrieval
        # But could use lexicons or past sentiment patterns
        return []

    def assess_confidence(self, query: Query, response_text: str) -> float:
        """Assess confidence in sentiment classification"""

        # Simple heuristic: stronger language = higher confidence
        strong_indicators = [
            "definitely", "clearly", "obviously", "strongly",
            "بوضوح", "بالتأكيد", "جداً"
        ]

        confidence = 0.6  # Base confidence

        text_lower = response_text.lower()
        for indicator in strong_indicators:
            if indicator in text_lower:
                confidence += 0.1

        return min(1.0, confidence)

    def _parse_sentiment_response(self, response_text: str) -> tuple[str, float]:
        """Extract sentiment class and confidence from response"""

        text_lower = response_text.lower()

        # Determine sentiment class
        if any(word in text_lower for word in ["positive", "إيجابي", "إيجابية"]):
            sentiment = "positive"
        elif any(word in text_lower for word in ["negative", "سلبي", "سلبية"]):
            sentiment = "negative"
        else:
            sentiment = "neutral"

        # Assess confidence
        confidence = self.assess_confidence(Query(id="temp", text="", language="en", query_type="sentiment"), response_text)

        return sentiment, confidence
