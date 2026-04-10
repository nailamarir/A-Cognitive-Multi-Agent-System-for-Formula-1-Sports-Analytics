"""Semantic Entropy computation for hallucination detection

Based on Farquhar et al. (2024) - "Detecting hallucinations in large language models using semantic entropy"
Reference: https://www.nature.com/articles/s41586-024-07421-0
"""

import numpy as np
from typing import List, Dict, Set
from collections import defaultdict
import openai
import os
from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN


class SemanticEntropyEstimator:
    """Estimates semantic entropy for LLM responses to detect hallucinations"""

    def __init__(
        self,
        num_samples: int = 10,
        clustering_threshold: float = 0.5,
        model_name: str = "gpt-4-turbo",
        embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
    ):
        """
        Args:
            num_samples: Number of response samples to generate
            clustering_threshold: Threshold for semantic clustering (higher = stricter)
            model_name: LLM model for generating paraphrases
            embedding_model: Sentence transformer for embeddings
        """
        self.num_samples = num_samples
        self.clustering_threshold = clustering_threshold
        self.model_name = model_name

        # Initialize OpenAI client
        self.client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        # Initialize sentence transformer
        self.embedder = SentenceTransformer(embedding_model)

    def compute_semantic_entropy(self, query: str, response: str, context: str = "") -> float:
        """
        Compute semantic entropy for a response given a query (Eq. 17)

        SE(r | q) = -Σ P(c | r, q) log P(c | r, q)

        where c ranges over semantic equivalence classes

        Args:
            query: The input question
            response: The original response
            context: Optional context for the query

        Returns:
            Semantic entropy value (0 = certain, higher = more uncertain)
        """
        # Step 1: Generate N paraphrased responses
        paraphrases = self._generate_paraphrases(query, response, context)

        if len(paraphrases) < 2:
            return 0.0  # Cannot compute entropy with <2 samples

        # Step 2: Cluster paraphrases into semantic equivalence classes
        equivalence_classes = self._cluster_by_meaning(paraphrases)

        # Step 3: Compute probability of each equivalence class
        total_samples = len(paraphrases)
        class_probabilities = []

        for class_members in equivalence_classes.values():
            prob = len(class_members) / total_samples
            class_probabilities.append(prob)

        # Step 4: Compute entropy
        entropy = -sum(p * np.log(p) for p in class_probabilities if p > 0)

        return float(entropy)

    def _generate_paraphrases(
        self,
        query: str,
        original_response: str,
        context: str = ""
    ) -> List[str]:
        """Generate N semantically equivalent responses"""

        paraphrases = [original_response]  # Include original

        # System prompt to encourage semantic diversity while maintaining factual consistency
        system_prompt = """You are a helpful assistant that generates alternative phrasings of answers.
Generate responses that convey the same factual information but with different wording.
Maintain factual accuracy - do not add or remove information."""

        for i in range(self.num_samples - 1):
            try:
                prompt = f"""Context: {context}

Question: {query}

Original answer: {original_response}

Generate an alternative phrasing of this answer that:
1. Conveys the same factual information
2. Uses different wording
3. Maintains the same meaning

Alternative answer:"""

                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.7 + (i * 0.1),  # Increase temperature slightly for diversity
                    max_tokens=300,
                )

                paraphrase = response.choices[0].message.content.strip()
                paraphrases.append(paraphrase)

            except Exception as e:
                print(f"Error generating paraphrase {i}: {e}")
                continue

        return paraphrases

    def _cluster_by_meaning(self, texts: List[str]) -> Dict[int, Set[int]]:
        """
        Cluster texts into semantic equivalence classes using embedding similarity

        Returns:
            Dictionary mapping cluster_id -> set of text indices
        """
        if len(texts) < 2:
            return {0: {0}}

        # Get embeddings
        embeddings = self.embedder.encode(texts)

        # Cluster using DBSCAN (density-based clustering)
        # eps controls how similar texts need to be to be in same cluster
        clustering = DBSCAN(
            eps=self.clustering_threshold,
            min_samples=1,
            metric='cosine'
        ).fit(embeddings)

        # Group by cluster label
        clusters = defaultdict(set)
        for idx, label in enumerate(clustering.labels_):
            clusters[int(label)].add(idx)

        return dict(clusters)

    def compute_claim_entropy(self, claim: str, query: str = "") -> float:
        """Compute semantic entropy for a single claim"""

        # Create a mini-query for the claim
        if not query:
            query = f"Is the following statement true: {claim}"

        return self.compute_semantic_entropy(query, claim)

    def estimate_max_entropy(self, num_classes: int = None) -> float:
        """
        Estimate maximum possible entropy for normalization

        For uniform distribution over n classes: SE_max = log(n)
        """
        if num_classes is None:
            num_classes = self.num_samples

        return float(np.log(num_classes))

    def is_high_uncertainty(
        self,
        entropy: float,
        threshold_percentile: float = 0.8
    ) -> bool:
        """
        Determine if entropy indicates high uncertainty

        Args:
            entropy: Computed semantic entropy
            threshold_percentile: What fraction of max entropy to use as threshold

        Returns:
            True if entropy exceeds threshold
        """
        max_entropy = self.estimate_max_entropy()
        threshold = threshold_percentile * max_entropy

        return entropy > threshold


def compute_normalized_entropy(entropy: float, max_entropy: float) -> float:
    """Normalize entropy to [0, 1] range"""
    if max_entropy == 0:
        return 0.0
    return min(1.0, entropy / max_entropy)
