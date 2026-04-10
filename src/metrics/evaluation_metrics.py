"""Evaluation metrics for experimental evaluation

Implements all metrics from Section V-A of the paper:
- Response quality
- Hallucination
- Planning
- Collaboration
- Calibration
- Efficiency
"""

import numpy as np
from typing import List, Dict, Tuple
from sklearn.metrics import accuracy_score, f1_score
from collections import defaultdict

from ..utils.types import (
    ExperimentResult, Response, VerificationResult,
    PlanGraph, DelegationDecision, ConfigurationType
)


class EvaluationMetrics:
    """Comprehensive evaluation metrics for AgentF1"""

    def __init__(self):
        self.results_by_config = defaultdict(list)

    def add_result(self, result: ExperimentResult):
        """Add experiment result to tracker"""
        self.results_by_config[result.configuration].append(result)

    # ========== RESPONSE QUALITY METRICS ==========

    def sentiment_accuracy(self, results: List[ExperimentResult]) -> float:
        """Sentiment classification accuracy"""
        y_true = []
        y_pred = []

        for result in results:
            if "ground_truth_sentiment" in result.metadata and "predicted_sentiment" in result.metadata:
                y_true.append(result.metadata["ground_truth_sentiment"])
                y_pred.append(result.metadata["predicted_sentiment"])

        if not y_true:
            return 0.0

        return accuracy_score(y_true, y_pred)

    def qa_accuracy(self, results: List[ExperimentResult]) -> float:
        """Q&A factual accuracy using exact match and F1"""
        exact_matches = 0
        f1_scores = []

        for result in results:
            if "ground_truth_answer" in result.metadata:
                ground_truth = result.metadata["ground_truth_answer"].lower().split()
                prediction = result.response.text.lower().split()

                # Exact match
                if set(ground_truth) == set(prediction):
                    exact_matches += 1

                # Token-level F1
                common = set(ground_truth) & set(prediction)
                if len(prediction) > 0 and len(ground_truth) > 0:
                    precision = len(common) / len(prediction)
                    recall = len(common) / len(ground_truth)
                    if precision + recall > 0:
                        f1 = 2 * precision * recall / (precision + recall)
                        f1_scores.append(f1)

        em_score = exact_matches / len(results) if results else 0.0
        f1_score = np.mean(f1_scores) if f1_scores else 0.0

        return (em_score + f1_score) / 2  # Average of EM and F1

    def factual_correctness(self, results: List[ExperimentResult]) -> float:
        """Factual correctness based on verification"""
        if not results:
            return 0.0

        correct_claims = 0
        total_claims = 0

        for result in results:
            if result.verification:
                verified = result.verification.verified_claims
                contradicted = result.verification.contradicted_claims
                total = (
                    verified +
                    result.verification.plausible_claims +
                    result.verification.unverified_claims +
                    contradicted
                )

                if total > 0:
                    correct_claims += verified
                    total_claims += total

        return correct_claims / total_claims if total_claims > 0 else 0.0

    # ========== HALLUCINATION METRICS ==========

    def hallucination_rate(self, results: List[ExperimentResult]) -> float:
        """Percentage of responses with hallucinations (contradicted claims)"""
        if not results:
            return 0.0

        hallucinated = sum(
            1 for r in results
            if r.verification and r.verification.contradicted_claims > 0
        )

        return hallucinated / len(results)

    def verification_precision(self, results: List[ExperimentResult]) -> float:
        """Precision of Critic in catching real errors"""
        # True positive: Critic flagged AND actually incorrect
        # False positive: Critic flagged BUT actually correct

        tp = sum(
            1 for r in results
            if r.verification and r.verification.revision_needed and r.verification.contradicted_claims > 0
        )

        flagged = sum(
            1 for r in results
            if r.verification and r.verification.revision_needed
        )

        return tp / flagged if flagged > 0 else 0.0

    def verification_recall(self, results: List[ExperimentResult]) -> float:
        """Recall of Critic (doesn't miss errors)"""
        # True positive: Has error AND Critic caught it
        # False negative: Has error BUT Critic missed it

        has_errors = sum(
            1 for r in results
            if r.verification and r.verification.contradicted_claims > 0
        )

        caught = sum(
            1 for r in results
            if r.verification and r.verification.contradicted_claims > 0 and r.verification.revision_needed
        )

        return caught / has_errors if has_errors > 0 else 0.0

    # ========== PLANNING METRICS ==========

    def plan_completeness_rate(self, results: List[ExperimentResult]) -> float:
        """Percentage of plans passing completeness check"""
        if not results:
            return 0.0

        complete_plans = sum(
            1 for r in results
            if r.plan_graph and r.plan_graph.completeness_score >= 0.7
        )

        return complete_plans / len(results)

    def average_plan_depth(self, results: List[ExperimentResult]) -> float:
        """Average depth of plan graphs"""
        depths = []

        for result in results:
            if result.plan_graph and result.plan_graph.nodes:
                max_depth = max(node.depth for node in result.plan_graph.nodes)
                depths.append(max_depth)

        return np.mean(depths) if depths else 0.0

    def replanning_frequency(self, results: List[ExperimentResult]) -> float:
        """Frequency of plan rejections requiring replanning"""
        if not results:
            return 0.0

        replanned = sum(
            1 for r in results
            if "replanned" in r.metadata and r.metadata["replanned"]
        )

        return replanned / len(results)

    # ========== COLLABORATION METRICS ==========

    def delegation_frequency(self, results: List[ExperimentResult]) -> float:
        """Average number of delegations per query"""
        delegations = [
            len(r.delegation_decisions) for r in results
            if r.delegation_decisions
        ]

        return np.mean(delegations) if delegations else 0.0

    def delegation_success_rate(self, results: List[ExperimentResult]) -> float:
        """Percentage of delegations that improved response quality"""
        successful = 0
        total = 0

        for result in results:
            for decision in result.delegation_decisions:
                if decision.target_agent is not None:  # Was a delegation
                    total += 1
                    # Success = verification confidence improved
                    if result.verification and result.verification.confidence_score > 0.7:
                        successful += 1

        return successful / total if total > 0 else 0.0

    def policy_entropy(self, policy_entropies: List[float]) -> float:
        """Average policy entropy (convergence indicator)"""
        return np.mean(policy_entropies) if policy_entropies else 0.0

    # ========== CALIBRATION METRICS ==========

    def expected_calibration_error(self, results: List[ExperimentResult], num_bins: int = 10) -> float:
        """
        Expected Calibration Error (ECE)

        ECE = Σ (|B_m|/n) |acc(B_m) - conf(B_m)|

        where B_m are bins of predictions grouped by confidence
        """
        if not results:
            return 0.0

        confidences = []
        accuracies = []

        for result in results:
            if result.response.confidence > 0:
                confidences.append(result.response.confidence)

                # Accuracy = 1 if verification passed, 0 otherwise
                if result.verification:
                    acc = 1.0 if result.verification.confidence_score >= 0.7 else 0.0
                else:
                    acc = 0.5  # Unknown
                accuracies.append(acc)

        if len(confidences) < num_bins:
            num_bins = max(1, len(confidences))

        # Bin predictions by confidence
        bins = np.linspace(0, 1, num_bins + 1)
        bin_indices = np.digitize(confidences, bins) - 1

        ece = 0.0
        for i in range(num_bins):
            bin_mask = (bin_indices == i)
            if bin_mask.sum() > 0:
                bin_confidence = np.mean(np.array(confidences)[bin_mask])
                bin_accuracy = np.mean(np.array(accuracies)[bin_mask])
                bin_weight = bin_mask.sum() / len(confidences)

                ece += bin_weight * abs(bin_accuracy - bin_confidence)

        return float(ece)

    # ========== EFFICIENCY METRICS ==========

    def average_latency(self, results: List[ExperimentResult]) -> float:
        """Average end-to-end latency in seconds"""
        latencies = [r.response.latency for r in results if r.response.latency > 0]
        return np.mean(latencies) if latencies else 0.0

    def total_tokens_consumed(self, results: List[ExperimentResult]) -> int:
        """Total tokens consumed across all queries"""
        return sum(r.response.tokens_consumed for r in results)

    def tokens_per_query(self, results: List[ExperimentResult]) -> float:
        """Average tokens per query"""
        if not results:
            return 0.0
        return self.total_tokens_consumed(results) / len(results)

    # ========== LANGUAGE-SPECIFIC METRICS ==========

    def arabic_english_gap(
        self,
        metric_func,
        results: List[ExperimentResult]
    ) -> Dict[str, float]:
        """
        Compute metric separately for Arabic and English queries
        Return gap percentage
        """
        arabic_results = [r for r in results if r.metadata.get("language") == "ar"]
        english_results = [r for r in results if r.metadata.get("language") == "en"]

        arabic_score = metric_func(arabic_results) if arabic_results else 0.0
        english_score = metric_func(english_results) if english_results else 0.0

        gap = english_score - arabic_score
        gap_percent = (gap / english_score * 100) if english_score > 0 else 0.0

        return {
            "arabic": arabic_score,
            "english": english_score,
            "gap": gap,
            "gap_percent": gap_percent,
        }

    # ========== AGGREGATE METRICS ==========

    def compute_all_metrics(
        self,
        configuration: ConfigurationType
    ) -> Dict[str, float]:
        """Compute all metrics for a configuration"""

        results = self.results_by_config[configuration]

        if not results:
            return {}

        metrics = {
            # Response quality
            "sentiment_accuracy": self.sentiment_accuracy(results),
            "qa_accuracy": self.qa_accuracy(results),
            "factual_correctness": self.factual_correctness(results),

            # Hallucination
            "hallucination_rate": self.hallucination_rate(results),
            "verification_precision": self.verification_precision(results),
            "verification_recall": self.verification_recall(results),

            # Planning
            "plan_completeness_rate": self.plan_completeness_rate(results),
            "average_plan_depth": self.average_plan_depth(results),
            "replanning_frequency": self.replanning_frequency(results),

            # Collaboration
            "delegation_frequency": self.delegation_frequency(results),
            "delegation_success_rate": self.delegation_success_rate(results),

            # Calibration
            "expected_calibration_error": self.expected_calibration_error(results),

            # Efficiency
            "average_latency": self.average_latency(results),
            "tokens_per_query": self.tokens_per_query(results),
        }

        return metrics

    def generate_comparison_table(self) -> Dict[ConfigurationType, Dict[str, float]]:
        """Generate comparison table across all configurations"""

        table = {}

        for config in ConfigurationType:
            if config in self.results_by_config:
                table[config] = self.compute_all_metrics(config)

        return table
