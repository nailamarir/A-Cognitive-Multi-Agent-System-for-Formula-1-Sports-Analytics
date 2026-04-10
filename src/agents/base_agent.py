"""Base agent class for all domain agents"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import time
import openai
import os
from dotenv import load_dotenv

from ..utils.types import (
    Query, Response, Evidence, AgentType, AgentState, Claim
)

load_dotenv()


class BaseAgent(ABC):
    """Abstract base class for all agents"""

    def __init__(
        self,
        agent_type: AgentType,
        model: str = "gpt-4-turbo",
        temperature: float = 0.7,
    ):
        self.agent_type = agent_type
        self.model = model
        self.temperature = temperature
        self.client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        # Agent state
        self.state = AgentState(
            agent_type=agent_type,
            confidence=0.5,
            retrieval_quality=0.0,
            performance_history=[],
            reliability_score=0.5,
        )

    @abstractmethod
    def process(self, query: Query, context: Optional[Dict[str, Any]] = None) -> Response:
        """Process a query and return a response"""
        pass

    @abstractmethod
    def retrieve_evidence(self, query: Query) -> List[Evidence]:
        """Retrieve relevant evidence for the query"""
        pass

    @abstractmethod
    def assess_confidence(self, query: Query, response_text: str) -> float:
        """Assess confidence in the response"""
        pass

    def call_llm(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 500,
    ) -> tuple[str, int]:
        """Call LLM and return response + token count"""
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=max_tokens,
        )

        text = response.choices[0].message.content
        tokens = response.usage.total_tokens

        return text, tokens

    def update_confidence(self, verification_confidence: float, learning_rate: float = 0.1):
        """Update agent confidence based on Critic feedback (Eq. 19)"""
        self.state.confidence = (
            self.state.confidence + learning_rate * (verification_confidence - self.state.confidence)
        )

    def update_reliability(self, window_size: int = 20):
        """Update agent reliability score (Eq. 21)"""
        if len(self.state.performance_history) == 0:
            return

        recent_scores = self.state.performance_history[-window_size:]
        self.state.reliability_score = sum(recent_scores) / len(recent_scores)

    def add_performance_score(self, score: float):
        """Add a performance score to history"""
        self.state.performance_history.append(score)
        self.update_reliability()

    def extract_claims(self, response_text: str) -> List[Claim]:
        """Extract structured claims from response text using NER and dependency parsing"""
        # Simple claim extraction using LLM
        # In production, use spaCy or similar for more robust extraction

        prompt = f"""Extract atomic factual claims from the following text.
For each claim, provide subject, predicate, and object in this format:
CLAIM: [subject] | [predicate] | [object]

Text: {response_text}

Extract claims:"""

        try:
            claims_text, _ = self.call_llm(prompt, max_tokens=300)
            claims = []

            for line in claims_text.split('\n'):
                if line.startswith('CLAIM:'):
                    parts = line.replace('CLAIM:', '').strip().split('|')
                    if len(parts) == 3:
                        claim = Claim(
                            subject=parts[0].strip(),
                            predicate=parts[1].strip(),
                            object=parts[2].strip(),
                            text=f"{parts[0].strip()} {parts[1].strip()} {parts[2].strip()}",
                        )
                        claims.append(claim)

            return claims

        except Exception as e:
            print(f"Error extracting claims: {e}")
            return []
