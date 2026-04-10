"""Critic-as-Teacher Self-Verification Module

Implements Chain-of-Verification (CoVe) + Semantic Entropy + Closed-Loop Feedback
Based on Algorithm 2 in the paper
"""

from typing import List, Dict, Tuple, Optional
import openai
import os

from ..utils.types import (
    Response, Claim, Evidence, EvidenceStatus, VerificationResult
)
from .semantic_entropy import SemanticEntropyEstimator


class CriticAsTeacher:
    """
    Critic-as-Teacher verification module that:
    1. Verifies responses using Chain-of-Verification
    2. Estimates uncertainty via semantic entropy
    3. Feeds confidence scores back as training signals
    """

    def __init__(
        self,
        model: str = "gpt-4-turbo",
        confidence_threshold: float = 0.7,
        se_max: float = 2.3,  # log(10) for 10 samples
        lambda_epistemic: float = 0.3,  # Weight for epistemic loss
        eta_calibration: float = 0.1,  # Learning rate for confidence recalibration
    ):
        """
        Args:
            model: LLM model for verification
            confidence_threshold: Minimum ρ to accept response without revision
            se_max: Maximum semantic entropy for normalization
            lambda_epistemic: Weight λ for epistemic loss (Eq. 20)
            eta_calibration: Learning rate η for confidence recalibration (Eq. 19)
        """
        self.model = model
        self.confidence_threshold = confidence_threshold
        self.se_max = se_max
        self.lambda_epistemic = lambda_epistemic
        self.eta_calibration = eta_calibration

        # Initialize clients
        self.client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.se_estimator = SemanticEntropyEstimator(num_samples=10)

    def verify(
        self,
        response: Response,
        knowledge_base: Dict[str, List[Evidence]],
    ) -> VerificationResult:
        """
        Main verification pipeline (Algorithm 2)

        Args:
            response: Agent response to verify
            knowledge_base: Knowledge sources for evidence matching

        Returns:
            VerificationResult with confidence score and feedback signals
        """
        # Stage 1: Extract structured claims
        claims = self._extract_claims(response.text)

        # Initialize counters
        n_v, n_p, n_u, n_x = 0, 0, 0, 0
        se_total = 0.0

        # Stage 2-4: Process each claim
        for claim in claims:
            # Stage 2: Generate verification question
            verification_question = self._generate_verification_question(claim)

            # Stage 3: Evidence matching
            status, evidence = self._match_evidence(
                claim,
                verification_question,
                knowledge_base,
            )
            claim.status = status
            claim.supporting_evidence = evidence

            # Update counters
            if status == EvidenceStatus.VERIFIED:
                n_v += 1
            elif status == EvidenceStatus.PLAUSIBLE:
                n_p += 1
            elif status == EvidenceStatus.UNVERIFIED:
                n_u += 1
            elif status == EvidenceStatus.CONTRADICTED:
                n_x += 1

            # Stage 4: Semantic entropy estimation
            claim_se = self.se_estimator.compute_claim_entropy(
                claim.text,
                query=response.metadata.get("query_text", ""),
            )
            se_total += claim_se

        n_total = len(claims)
        if n_total == 0:
            # No claims to verify
            return VerificationResult(
                response_id=response.query_id,
                confidence_score=0.5,
                verified_claims=0,
                plausible_claims=0,
                unverified_claims=0,
                contradicted_claims=0,
                semantic_entropy=0.0,
                revision_needed=True,
                revision_strategy="escalate",
            )

        # Stage 5: Composite confidence scoring (Eq. 18)
        evidence_score = (n_v + 0.5 * n_p) / n_total
        contradiction_penalty = 1 - (n_x / n_total)
        entropy_penalty = 1 - (se_total / (n_total * self.se_max))

        rho = evidence_score * contradiction_penalty * entropy_penalty

        # Determine if revision is needed and strategy
        revision_needed = rho < self.confidence_threshold
        revision_strategy = None
        updated_response = None

        if revision_needed:
            if n_x > 0:
                # Contradicted claims → targeted revision
                revision_strategy = "targeted"
                updated_response = self._targeted_revision(
                    response.text, claims, knowledge_base
                )
            elif n_u > n_v:
                # Many unverified claims → epistemic hedging
                revision_strategy = "hedging"
                updated_response = self._apply_epistemic_hedging(
                    response.text, claims
                )
            else:
                # High uncertainty → escalate
                revision_strategy = "escalate"

        # Prepare feedback signals for Critic-as-Teacher
        feedback_signals = {
            "rho": rho,
            "calibration_delta": 0.0,  # Will be computed by agent
            "epistemic_loss": self.lambda_epistemic * (1 - rho),
            "reliability_update": rho,
        }

        return VerificationResult(
            response_id=response.query_id,
            confidence_score=rho,
            verified_claims=n_v,
            plausible_claims=n_p,
            unverified_claims=n_u,
            contradicted_claims=n_x,
            semantic_entropy=se_total / n_total if n_total > 0 else 0.0,
            revision_needed=revision_needed,
            revision_strategy=revision_strategy,
            updated_response=updated_response,
            feedback_signals=feedback_signals,
        )

    def _extract_claims(self, response_text: str) -> List[Claim]:
        """Stage 1: Extract structured claims (Eq. 15)"""

        prompt = f"""Extract atomic factual claims from the following text.
For each claim, identify the subject, predicate, and object.

Format each claim as:
CLAIM: [subject] | [predicate] | [object]

Text:
{response_text}

Claims:"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert at extracting structured factual claims from text.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=500,
            )

            claims_text = response.choices[0].message.content
            claims = []

            for line in claims_text.split('\n'):
                line = line.strip()
                if line.startswith('CLAIM:'):
                    parts = line.replace('CLAIM:', '').strip().split('|')
                    if len(parts) >= 3:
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

    def _generate_verification_question(self, claim: Claim) -> str:
        """Stage 2: Generate verification question (Eq. 16)"""

        prompt = f"""Generate a factual question that would verify the following claim:

Claim: {claim.text}

The question should be answerable with factual evidence and directly test the claim's validity.

Question:"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=100,
            )

            return response.choices[0].message.content.strip()

        except Exception as e:
            print(f"Error generating verification question: {e}")
            return f"Is it true that {claim.text}?"

    def _match_evidence(
        self,
        claim: Claim,
        verification_question: str,
        knowledge_base: Dict[str, List[Evidence]],
    ) -> Tuple[EvidenceStatus, List[Evidence]]:
        """Stage 3: Match claim against knowledge base evidence"""

        # Retrieve relevant evidence
        all_evidence = []
        for source_type, evidence_list in knowledge_base.items():
            all_evidence.extend(evidence_list)

        if not all_evidence:
            return EvidenceStatus.UNVERIFIED, []

        # Sort by relevance score
        all_evidence.sort(key=lambda e: e.score, reverse=True)
        top_evidence = all_evidence[:5]  # Top 5 most relevant

        # Use LLM to cross-validate claim against evidence
        evidence_texts = "\n\n".join([
            f"Evidence {i+1} (from {e.source}): {e.content}"
            for i, e in enumerate(top_evidence)
        ])

        prompt = f"""Given the following evidence, classify the status of this claim:

Claim: {claim.text}

Evidence:
{evidence_texts}

Classify the claim as one of:
- VERIFIED: Directly confirmed by evidence
- PLAUSIBLE: Consistent with evidence but not directly confirmed
- UNVERIFIED: No supporting evidence found
- CONTRADICTED: Conflicts with evidence

Classification:"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=50,
            )

            result = response.choices[0].message.content.strip().upper()

            if "VERIFIED" in result:
                return EvidenceStatus.VERIFIED, top_evidence
            elif "PLAUSIBLE" in result:
                return EvidenceStatus.PLAUSIBLE, top_evidence
            elif "CONTRADICTED" in result:
                return EvidenceStatus.CONTRADICTED, top_evidence
            else:
                return EvidenceStatus.UNVERIFIED, []

        except Exception as e:
            print(f"Error matching evidence: {e}")
            return EvidenceStatus.UNVERIFIED, []

    def _targeted_revision(
        self,
        response_text: str,
        claims: List[Claim],
        knowledge_base: Dict[str, List[Evidence]],
    ) -> str:
        """Targeted revision for contradicted claims"""

        contradicted = [c for c in claims if c.status == EvidenceStatus.CONTRADICTED]

        if not contradicted:
            return response_text

        corrections = []
        for claim in contradicted:
            if claim.supporting_evidence:
                correct_info = claim.supporting_evidence[0].content
                corrections.append(
                    f"- Claim '{claim.text}' is contradicted by evidence. "
                    f"Correct information: {correct_info}"
                )

        corrections_text = "\n".join(corrections)

        prompt = f"""Revise the following response by correcting contradicted claims:

Original response:
{response_text}

Corrections needed:
{corrections_text}

Provide a revised response that fixes the errors while maintaining coherence:"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=500,
            )

            return response.choices[0].message.content.strip()

        except Exception as e:
            print(f"Error in targeted revision: {e}")
            return response_text

    def _apply_epistemic_hedging(
        self,
        response_text: str,
        claims: List[Claim],
    ) -> str:
        """Apply epistemic hedging for unverified claims"""

        unverified = [c for c in claims if c.status == EvidenceStatus.UNVERIFIED]

        if not unverified:
            return response_text

        prompt = f"""Revise the following response to add appropriate hedging language for uncertain claims.

Use phrases like "According to available information...", "It appears that...", or "Based on current data..."
Only hedge claims that are not fully verified.

Original response:
{response_text}

Revised response with appropriate hedging:"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=500,
            )

            return response.choices[0].message.content.strip()

        except Exception as e:
            print(f"Error applying hedging: {e}")
            return response_text

    def compute_epistemic_loss(self, rho: float) -> float:
        """Compute epistemic loss term (Eq. 20)"""
        return self.lambda_epistemic * (1 - rho)

    def get_calibration_delta(self, agent_confidence: float, rho: float) -> float:
        """Compute calibration adjustment (Eq. 19)"""
        return self.eta_calibration * (rho - agent_confidence)
