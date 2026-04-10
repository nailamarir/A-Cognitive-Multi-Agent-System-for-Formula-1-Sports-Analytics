"""Main experiment runner for all ablation studies

Runs all five configurations and generates comprehensive results
"""

import json
import os
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm
import numpy as np

from ..utils.types import Query, Evidence, ConfigurationType, QueryType, ExperimentResult
from ..agents.sentiment_agent import SentimentAgent
from ..agents.base_agent import BaseAgent
from ..planning.hierarchical_planner import HierarchicalPlanner
from ..collaboration.contextual_bandit import ContextualBanditCollaboration
from ..verification.critic_as_teacher import CriticAsTeacher
from ..metrics.evaluation_metrics import EvaluationMetrics
from .configurations import (
    BaselineConfiguration,
    RAGOnlyConfiguration,
    MultiAgentFixedConfiguration,
    MultiAgentLearnedConfiguration,
    FullSystemConfiguration,
)


class ExperimentRunner:
    """Orchestrates all experiments and collects results"""

    def __init__(
        self,
        output_dir: str = "results",
        num_training_episodes: int = 200,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.num_training_episodes = num_training_episodes

        # Initialize metrics tracker
        self.metrics = EvaluationMetrics()

        # Initialize components (will be created in setup)
        self.agents = {}
        self.planner = None
        self.collaboration_policy = None
        self.critic = None

    def setup(self):
        """Initialize all components"""

        print("Setting up experiment components...")

        # Initialize agents
        from ..utils.types import AgentType

        self.agents = {
            AgentType.SENTIMENT: SentimentAgent(),
            # Add other agents as needed
            # AgentType.SUMMARY: SummaryAgent(),
            # AgentType.QA: QAAgent(),
            # etc.
        }

        # Initialize planner
        self.planner = HierarchicalPlanner()

        # Initialize collaboration policy
        self.collaboration_policy = ContextualBanditCollaboration(
            agent_types=list(self.agents.keys())
        )

        # Initialize Critic
        self.critic = CriticAsTeacher()

        print("Setup complete!")

    def load_dataset(self, dataset_path: str) -> List[Query]:
        """Load queries from dataset"""

        print(f"Loading dataset from {dataset_path}...")

        # Load JSON dataset
        with open(dataset_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        queries = []
        for item in data:
            query = Query(
                id=item.get("id", f"q_{len(queries)}"),
                text=item["text"],
                language=item.get("language", "en"),
                query_type=QueryType(item.get("type", "factual_qa")),
                ground_truth=item.get("ground_truth"),
                metadata=item.get("metadata", {}),
            )
            queries.append(query)

        print(f"Loaded {len(queries)} queries")
        return queries

    def load_knowledge_base(self, kb_path: str) -> Dict[str, List[Evidence]]:
        """Load knowledge base"""

        print(f"Loading knowledge base from {kb_path}...")

        with open(kb_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        knowledge_base = {}

        for source_type, items in data.items():
            evidence_list = []
            for item in items:
                evidence = Evidence(
                    source=item.get("source", "unknown"),
                    content=item["content"],
                    score=item.get("score", 0.5),
                    evidence_type=source_type,
                    metadata=item.get("metadata", {}),
                )
                evidence_list.append(evidence)

            knowledge_base[source_type] = evidence_list

        print(f"Loaded knowledge base with {len(knowledge_base)} source types")
        return knowledge_base

    def train_collaboration_policy(
        self,
        training_queries: List[Query],
        knowledge_base: Dict[str, List[Evidence]],
    ):
        """
        Pre-train collaboration policy on training set

        This simulates the learning phase before evaluation
        """

        print(f"\nTraining collaboration policy for {self.num_training_episodes} episodes...")

        for episode in tqdm(range(self.num_training_episodes), desc="Training"):

            # Sample query
            query = np.random.choice(training_queries)

            # Simulate interaction and collect reward
            # (Simplified version - in practice, actually execute)

            # Random query embedding
            query_embedding = np.random.randn(384)

            # Simulate agent state
            from ..utils.types import AgentState, AgentType
            agent_state = AgentState(
                agent_type=AgentType.QA,
                confidence=np.random.rand(),
                retrieval_quality=np.random.rand(),
            )

            # Select action
            decision = self.collaboration_policy.select_action(
                query,
                AgentType.QA,
                agent_state,
                query_embedding,
            )

            # Simulate reward
            reward = self.collaboration_policy.compute_reward(
                verification_confidence=np.random.rand(),
                latency=np.random.uniform(0.5, 2.0),
                has_hallucination=np.random.rand() < 0.2,
            )

            # Store experience
            context = self.collaboration_policy._construct_context(
                query_embedding,
                agent_state,
                query.query_type,
            )

            action_idx = 0 if decision.target_agent is None else (
                list(self.agents.keys()).index(decision.target_agent) + 1
            )

            self.collaboration_policy.store_experience(context, action_idx, reward)

            # Update policy periodically
            if episode % 10 == 0 and episode > 0:
                loss = self.collaboration_policy.update_policy()
                if loss is not None and episode % 50 == 0:
                    print(f"  Episode {episode}: Loss = {loss:.4f}, ε = {self.collaboration_policy.epsilon:.3f}")

        print("Training complete!")

        # Save policy
        policy_path = self.output_dir / "collaboration_policy.pt"
        self.collaboration_policy.save_policy(str(policy_path))
        print(f"Saved policy to {policy_path}")

    def run_configuration(
        self,
        config,
        test_queries: List[Query],
        knowledge_base: Dict[str, List[Evidence]],
    ) -> List[ExperimentResult]:
        """Run one configuration on all test queries"""

        results = []

        print(f"\nRunning {config.config_type.value}...")

        for query in tqdm(test_queries, desc=f"{config.config_type.value}"):
            try:
                result = config.process_query(query, knowledge_base)
                results.append(result)
                self.metrics.add_result(result)

            except Exception as e:
                print(f"Error processing query {query.id}: {e}")
                continue

        return results

    def run_all_experiments(
        self,
        test_queries: List[Query],
        knowledge_base: Dict[str, List[Evidence]],
    ):
        """Run all five ablation configurations"""

        print("\n" + "=" * 60)
        print("RUNNING ALL ABLATION STUDIES")
        print("=" * 60)

        # Configuration 1: Baseline
        baseline = BaselineConfiguration()
        baseline_results = self.run_configuration(baseline, test_queries, knowledge_base)

        # Configuration 2: RAG-Only
        rag_only = RAGOnlyConfiguration()
        rag_results = self.run_configuration(rag_only, test_queries, knowledge_base)

        # Configuration 3: Multi-Agent-Fixed
        multi_fixed = MultiAgentFixedConfiguration(agents=self.agents)
        fixed_results = self.run_configuration(multi_fixed, test_queries, knowledge_base)

        # Configuration 4: Multi-Agent-Learned
        multi_learned = MultiAgentLearnedConfiguration(
            agents=self.agents,
            collaboration_policy=self.collaboration_policy,
        )
        learned_results = self.run_configuration(multi_learned, test_queries, knowledge_base)

        # Configuration 5: Full System
        full_system = FullSystemConfiguration(
            agents=self.agents,
            planner=self.planner,
            collaboration_policy=self.collaboration_policy,
            critic=self.critic,
        )
        full_results = self.run_configuration(full_system, test_queries, knowledge_base)

        print("\n" + "=" * 60)
        print("ALL EXPERIMENTS COMPLETE")
        print("=" * 60)

        return {
            ConfigurationType.BASELINE: baseline_results,
            ConfigurationType.RAG_ONLY: rag_results,
            ConfigurationType.MULTI_AGENT_FIXED: fixed_results,
            ConfigurationType.MULTI_AGENT_LEARNED: learned_results,
            ConfigurationType.FULL_SYSTEM: full_results,
        }

    def generate_results_table(self):
        """Generate comparison table across configurations"""

        print("\nGenerating results table...")

        table = self.metrics.generate_comparison_table()

        # Print table
        print("\n" + "=" * 80)
        print("MAIN RESULTS TABLE (Table V-B)")
        print("=" * 80)

        # Header
        metrics_list = [
            "sentiment_accuracy",
            "qa_accuracy",
            "factual_correctness",
            "hallucination_rate",
            "verification_precision",
            "verification_recall",
            "plan_completeness_rate",
            "average_plan_depth",
            "delegation_frequency",
            "expected_calibration_error",
            "average_latency",
            "tokens_per_query",
        ]

        print(f"{'Metric':<30}", end="")
        for config in ConfigurationType:
            print(f"{config.value[:10]:>12}", end="")
        print()
        print("-" * 80)

        for metric in metrics_list:
            print(f"{metric:<30}", end="")
            for config in ConfigurationType:
                if config in table and metric in table[config]:
                    value = table[config][metric]
                    print(f"{value:>12.3f}", end="")
                else:
                    print(f"{'N/A':>12}", end="")
            print()

        # Save to JSON
        output_path = self.output_dir / "main_results_table.json"
        with open(output_path, 'w') as f:
            # Convert enum keys to strings for JSON
            serializable_table = {
                config.value: metrics
                for config, metrics in table.items()
            }
            json.dump(serializable_table, f, indent=2)

        print(f"\nResults saved to {output_path}")

        return table

    def save_all_results(self, all_results: Dict[ConfigurationType, List[ExperimentResult]]):
        """Save detailed results for all configurations"""

        for config, results in all_results.items():
            output_path = self.output_dir / f"{config.value}_detailed_results.json"

            serialized = []
            for result in results:
                serialized.append({
                    "query_id": result.query_id,
                    "response_text": result.response.text,
                    "confidence": result.response.confidence,
                    "latency": result.response.latency,
                    "tokens": result.response.tokens_consumed,
                    "verification_confidence": result.verification.confidence_score if result.verification else None,
                    "hallucination_detected": result.verification.contradicted_claims > 0 if result.verification else None,
                    "plan_completeness": result.plan_graph.completeness_score if result.plan_graph else None,
                })

            with open(output_path, 'w') as f:
                json.dump(serialized, f, indent=2)

            print(f"Saved detailed results for {config.value} to {output_path}")


def main():
    """Main entry point"""

    # Initialize runner
    runner = ExperimentRunner(output_dir="results", num_training_episodes=200)

    # Setup components
    runner.setup()

    # Load data (you'll need to provide these paths)
    # For now, create dummy data
    print("\nNote: Using dummy data. Replace with actual dataset paths.")

    # Dummy queries
    test_queries = [
        Query(
            id=f"q{i}",
            text=f"Sample F1 question {i}",
            language="en",
            query_type=QueryType.FACTUAL_QA,
        )
        for i in range(10)
    ]

    # Dummy knowledge base
    knowledge_base = {
        "passages": [
            Evidence(
                source="f1_kb",
                content="Sample F1 knowledge",
                score=0.8,
                evidence_type="passage",
            )
        ]
    }

    # Train collaboration policy
    runner.train_collaboration_policy(test_queries, knowledge_base)

    # Run all experiments
    all_results = runner.run_all_experiments(test_queries, knowledge_base)

    # Generate results
    runner.generate_results_table()

    # Save detailed results
    runner.save_all_results(all_results)

    print("\n✓ All experiments completed successfully!")


if __name__ == "__main__":
    main()
