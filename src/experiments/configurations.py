"""Five ablation configurations for experimental evaluation

Based on Section V-A of the paper
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import openai
import os

from ..utils.types import (
    Query, Response, Evidence, ExperimentResult,
    ConfigurationType, AgentType, VerificationResult, PlanGraph
)
from ..agents.base_agent import BaseAgent
from ..planning.hierarchical_planner import HierarchicalPlanner
from ..collaboration.contextual_bandit import ContextualBanditCollaboration
from ..verification.critic_as_teacher import CriticAsTeacher


class BaseConfiguration(ABC):
    """Base class for all configurations"""

    def __init__(self, config_type: ConfigurationType):
        self.config_type = config_type
        self.client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    @abstractmethod
    def process_query(self, query: Query, knowledge_base: Dict[str, List[Evidence]]) -> ExperimentResult:
        """Process a query and return experiment result"""
        pass


class BaselineConfiguration(BaseConfiguration):
    """
    Baseline: Single GPT-4 prompt, no retrieval, no agents

    Most naive approach - direct LLM call without any enhancements
    """

    def __init__(self):
        super().__init__(ConfigurationType.BASELINE)

    def process_query(self, query: Query, knowledge_base: Dict[str, List[Evidence]]) -> ExperimentResult:
        """Process query with single GPT-4 call"""

        start_time = __import__('time').time()

        # Simple system prompt
        system_prompt = """You are a helpful F1 assistant. Answer the user's question concisely."""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4-turbo",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query.text}
                ],
                temperature=0.7,
                max_tokens=500,
            )

            response_text = response.choices[0].message.content
            tokens = response.usage.total_tokens

        except Exception as e:
            response_text = f"Error: {e}"
            tokens = 0

        latency = __import__('time').time() - start_time

        # Create response object
        result_response = Response(
            query_id=query.id,
            text=response_text,
            agent_type=AgentType.QA,  # Generic
            confidence=0.5,  # No confidence estimation
            evidence=[],
            claims=[],
            latency=latency,
            tokens_consumed=tokens,
            metadata={"language": query.language}
        )

        return ExperimentResult(
            configuration=self.config_type,
            query_id=query.id,
            response=result_response,
            verification=None,  # No verification
            plan_graph=None,  # No planning
            delegation_decisions=[],  # No collaboration
            metrics={},
        )


class RAGOnlyConfiguration(BaseConfiguration):
    """
    RAG-Only: GPT-4 with retrieval, single agent

    Adds retrieval but still single-agent, no multi-agent collaboration
    """

    def __init__(self, embedding_model: str = "text-embedding-3-small"):
        super().__init__(ConfigurationType.RAG_ONLY)
        self.embedding_model = embedding_model

    def process_query(self, query: Query, knowledge_base: Dict[str, List[Evidence]]) -> ExperimentResult:
        """Process query with retrieval"""

        start_time = __import__('time').time()

        # Retrieve relevant passages
        evidence = self._retrieve_top_k(query, knowledge_base, k=3)

        # Construct prompt with evidence
        evidence_text = "\n\n".join([f"[{e.source}] {e.content}" for e in evidence])

        system_prompt = """You are an F1 assistant with access to knowledge sources.
Answer based on the provided evidence."""

        user_prompt = f"""Evidence:
{evidence_text}

Question: {query.text}

Answer:"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4-turbo",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.7,
                max_tokens=500,
            )

            response_text = response.choices[0].message.content
            tokens = response.usage.total_tokens

        except Exception as e:
            response_text = f"Error: {e}"
            tokens = 0

        latency = __import__('time').time() - start_time

        result_response = Response(
            query_id=query.id,
            text=response_text,
            agent_type=AgentType.QA,
            confidence=0.6,
            evidence=evidence,
            claims=[],
            latency=latency,
            tokens_consumed=tokens,
            metadata={"language": query.language}
        )

        return ExperimentResult(
            configuration=self.config_type,
            query_id=query.id,
            response=result_response,
            verification=None,
            plan_graph=None,
            delegation_decisions=[],
            metrics={},
        )

    def _retrieve_top_k(
        self,
        query: Query,
        knowledge_base: Dict[str, List[Evidence]],
        k: int = 3
    ) -> List[Evidence]:
        """Retrieve top-k most relevant evidence"""

        all_evidence = []
        for source_type, evidence_list in knowledge_base.items():
            all_evidence.extend(evidence_list)

        # Sort by relevance score (assuming pre-computed)
        all_evidence.sort(key=lambda e: e.score, reverse=True)

        return all_evidence[:k]


class MultiAgentFixedConfiguration(BaseConfiguration):
    """
    Multi-Agent-Fixed: Full agent ensemble with hand-crafted thresholds

    Uses multiple agents but with static routing rules and fixed thresholds
    """

    def __init__(self, agents: Dict[AgentType, BaseAgent]):
        super().__init__(ConfigurationType.MULTI_AGENT_FIXED)
        self.agents = agents
        self.confidence_threshold = 0.7  # Hand-crafted threshold

    def process_query(self, query: Query, knowledge_base: Dict[str, List[Evidence]]) -> ExperimentResult:
        """Process query with fixed multi-agent routing"""

        # Fixed routing based on query type
        primary_agent = self._route_query(query)

        # Primary agent processes
        response = primary_agent.process(query)

        # Fixed delegation rule: if confidence < threshold, delegate to QA agent
        delegation_decisions = []
        if response.confidence < self.confidence_threshold and primary_agent.agent_type != AgentType.QA:
            from ..utils.types import DelegationDecision

            decision = DelegationDecision(
                source_agent=primary_agent.agent_type,
                target_agent=AgentType.QA,
                context_features={"confidence": response.confidence},
                policy_probability=1.0,  # Deterministic rule
                is_exploration=False,
            )
            delegation_decisions.append(decision)

            # Delegate to QA agent
            if AgentType.QA in self.agents:
                response = self.agents[AgentType.QA].process(query)

        return ExperimentResult(
            configuration=self.config_type,
            query_id=query.id,
            response=response,
            verification=None,  # No Critic
            plan_graph=None,  # No hierarchical planning
            delegation_decisions=delegation_decisions,
            metrics={},
        )

    def _route_query(self, query: Query) -> BaseAgent:
        """Fixed routing rules"""

        query_type_map = {
            "sentiment": AgentType.SENTIMENT,
            "summary": AgentType.SUMMARY,
            "temporal": AgentType.CALENDAR,
            "telemetry": AgentType.TELEMETRY,
            "knowledge": AgentType.KNOWLEDGE,
            "factual_qa": AgentType.QA,
        }

        agent_type = query_type_map.get(query.query_type.value, AgentType.QA)

        return self.agents.get(agent_type, self.agents[AgentType.QA])


class MultiAgentLearnedConfiguration(BaseConfiguration):
    """
    Multi-Agent-Learned: Learned collaboration via contextual bandit (no Critic)

    Uses learned delegation policies but no verification feedback loop
    """

    def __init__(
        self,
        agents: Dict[AgentType, BaseAgent],
        collaboration_policy: ContextualBanditCollaboration,
    ):
        super().__init__(ConfigurationType.MULTI_AGENT_LEARNED)
        self.agents = agents
        self.collaboration_policy = collaboration_policy

    def process_query(self, query: Query, knowledge_base: Dict[str, List[Evidence]]) -> ExperimentResult:
        """Process query with learned collaboration"""

        # Route to primary agent
        primary_agent = self._route_query(query)

        # Get query embedding
        query_embedding = self._get_query_embedding(query.text)

        # Learned delegation decision
        decision = self.collaboration_policy.select_action(
            query,
            primary_agent.agent_type,
            primary_agent.state,
            query_embedding,
        )

        # Process with selected agent
        if decision.target_agent is None:
            # Self-handle
            response = primary_agent.process(query)
        else:
            # Delegate
            if decision.target_agent in self.agents:
                response = self.agents[decision.target_agent].process(query)
            else:
                response = primary_agent.process(query)

        return ExperimentResult(
            configuration=self.config_type,
            query_id=query.id,
            response=response,
            verification=None,  # No Critic
            plan_graph=None,  # No hierarchical planning (yet)
            delegation_decisions=[decision],
            metrics={},
        )

    def _route_query(self, query: Query) -> BaseAgent:
        """Initial routing (before learned delegation)"""
        agent_type = AgentType.QA  # Default
        return self.agents.get(agent_type, list(self.agents.values())[0])

    def _get_query_embedding(self, text: str) -> Any:
        """Get query embedding for context"""
        try:
            response = self.client.embeddings.create(
                model="text-embedding-3-small",
                input=text
            )
            return __import__('numpy').array(response.data[0].embedding)
        except:
            return __import__('numpy').random.randn(384)  # Fallback


class FullSystemConfiguration(BaseConfiguration):
    """
    Full System: Everything

    Learned collaboration + hierarchical planner + Critic-as-Teacher
    """

    def __init__(
        self,
        agents: Dict[AgentType, BaseAgent],
        planner: HierarchicalPlanner,
        collaboration_policy: ContextualBanditCollaboration,
        critic: CriticAsTeacher,
    ):
        super().__init__(ConfigurationType.FULL_SYSTEM)
        self.agents = agents
        self.planner = planner
        self.collaboration_policy = collaboration_policy
        self.critic = critic

    def process_query(self, query: Query, knowledge_base: Dict[str, List[Evidence]]) -> ExperimentResult:
        """Process query with full system"""

        # Step 1: Generate hierarchical plan
        plan_graph = self.planner.generate_plan(query)

        # Step 2: Execute plan with learned collaboration
        response, delegation_decisions = self._execute_plan(plan_graph, query, knowledge_base)

        # Step 3: Critic-as-Teacher verification
        verification = self.critic.verify(response, knowledge_base)

        # Step 4: Apply revision if needed
        if verification.revision_needed and verification.updated_response:
            response.text = verification.updated_response
            response.metadata["revised"] = True

        # Step 5: Feedback to agents (Critic-as-Teacher)
        for agent in self.agents.values():
            agent.update_confidence(
                verification.confidence_score,
                learning_rate=self.critic.eta_calibration
            )
            agent.add_performance_score(verification.confidence_score)

        return ExperimentResult(
            configuration=self.config_type,
            query_id=query.id,
            response=response,
            verification=verification,
            plan_graph=plan_graph,
            delegation_decisions=delegation_decisions,
            metrics={},
        )

    def _execute_plan(
        self,
        plan: PlanGraph,
        query: Query,
        knowledge_base: Dict[str, List[Evidence]]
    ) -> tuple[Response, List]:
        """Execute plan graph with collaboration"""

        delegation_decisions = []

        # For simplicity, execute nodes in topological order
        # In practice, respect dependencies

        final_response = None

        for node in plan.nodes:
            agent = self.agents.get(node.assigned_agent)
            if agent:
                # Create sub-query for this task
                sub_query = Query(
                    id=f"{query.id}_{node.task_id}",
                    text=node.task_description,
                    language=query.language,
                    query_type=query.query_type,
                )

                response = agent.process(sub_query)
                final_response = response  # Last response is final

        return final_response, delegation_decisions
