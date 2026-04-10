"""Core type definitions for AgentF1 framework"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple, Literal
from enum import Enum


class AgentType(Enum):
    """Agent types in the system"""
    SENTIMENT = "sentiment"
    SUMMARY = "summary"
    QA = "qa"
    CALENDAR = "calendar"
    TELEMETRY = "telemetry"
    KNOWLEDGE = "knowledge"


class QueryType(Enum):
    """Types of user queries"""
    SENTIMENT = "sentiment"
    SUMMARY = "summary"
    FACTUAL_QA = "factual_qa"
    TEMPORAL = "temporal"
    TELEMETRY = "telemetry"
    KNOWLEDGE = "knowledge"


class EvidenceStatus(Enum):
    """Status of claim verification"""
    VERIFIED = "verified"  # v
    PLAUSIBLE = "plausible"  # p
    UNVERIFIED = "unverified"  # u
    CONTRADICTED = "contradicted"  # x


class ConfigurationType(Enum):
    """Five ablation configurations"""
    BASELINE = "baseline"  # Single GPT-4, no retrieval, no agents
    RAG_ONLY = "rag_only"  # GPT-4 with retrieval, single agent
    MULTI_AGENT_FIXED = "multi_agent_fixed"  # Fixed thresholds
    MULTI_AGENT_LEARNED = "multi_agent_learned"  # Learned collaboration, no Critic
    FULL_SYSTEM = "full_system"  # Everything


@dataclass
class Query:
    """User query"""
    id: str
    text: str
    language: Literal["en", "ar"]
    query_type: QueryType
    ground_truth: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Evidence:
    """Evidence item retrieved from knowledge base"""
    source: str
    content: str
    score: float  # Relevance score
    evidence_type: str  # "passage", "telemetry", "calendar"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Claim:
    """Atomic factual claim extracted from response"""
    subject: str
    predicate: str
    object: str
    text: str  # Natural language form
    status: Optional[EvidenceStatus] = None
    supporting_evidence: List[Evidence] = field(default_factory=list)


@dataclass
class PlanNode:
    """Node in hierarchical plan graph"""
    task_id: str
    task_description: str
    assigned_agent: AgentType
    expected_evidence_type: str
    depth: int
    dependencies: List[str] = field(default_factory=list)  # List of task_ids this depends on
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PlanGraph:
    """Hierarchical plan graph (DAG)"""
    query_id: str
    nodes: List[PlanNode]
    edges: List[Tuple[str, str]]  # (source_task_id, target_task_id)
    is_valid: bool = False
    completeness_score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate DAG structure"""
        self.is_valid = self._check_dag_validity()

    def _check_dag_validity(self) -> bool:
        """Check if graph is a valid DAG (acyclic and connected)"""
        # Simple cycle detection using DFS
        from collections import defaultdict, deque

        if not self.nodes:
            return False

        # Build adjacency list
        adj = defaultdict(list)
        for src, tgt in self.edges:
            adj[src].append(tgt)

        # Check for cycles using DFS
        visited = set()
        rec_stack = set()

        def has_cycle(node_id):
            visited.add(node_id)
            rec_stack.add(node_id)

            for neighbor in adj[node_id]:
                if neighbor not in visited:
                    if has_cycle(neighbor):
                        return True
                elif neighbor in rec_stack:
                    return True

            rec_stack.remove(node_id)
            return False

        for node in self.nodes:
            if node.task_id not in visited:
                if has_cycle(node.task_id):
                    return False

        return True


@dataclass
class AgentState:
    """Internal state of an agent"""
    agent_type: AgentType
    confidence: float  # Current confidence score
    retrieval_quality: float  # Quality of latest retrieval
    performance_history: List[float] = field(default_factory=list)
    reliability_score: float = 0.5  # Running reliability
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Response:
    """Agent response"""
    query_id: str
    text: str
    agent_type: AgentType
    confidence: float
    evidence: List[Evidence] = field(default_factory=list)
    claims: List[Claim] = field(default_factory=list)
    verification_confidence: Optional[float] = None  # Critic confidence ρ
    semantic_entropy: Optional[float] = None
    latency: float = 0.0  # Response time in seconds
    tokens_consumed: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationResult:
    """Result from Critic-as-Teacher verification"""
    response_id: str
    confidence_score: float  # ρ
    verified_claims: int  # n_v
    plausible_claims: int  # n_p
    unverified_claims: int  # n_u
    contradicted_claims: int  # n_x
    semantic_entropy: float  # SE
    revision_needed: bool
    revision_strategy: Optional[str] = None  # "targeted", "hedging", "escalate"
    updated_response: Optional[str] = None
    feedback_signals: Dict[str, float] = field(default_factory=dict)


@dataclass
class DelegationDecision:
    """Delegation decision made by collaboration policy"""
    source_agent: AgentType
    target_agent: Optional[AgentType]  # None if self-handle
    context_features: Dict[str, float]
    policy_probability: float
    is_exploration: bool  # True if ε-greedy exploration


@dataclass
class Reward:
    """Reward signal for policy learning"""
    delegation_decision_id: str
    verification_confidence: float  # ρ
    latency_penalty: float  # -β * Δt
    hallucination_penalty: float  # -γ * I[halluc]
    total_reward: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentResult:
    """Results from a single experiment run"""
    configuration: ConfigurationType
    query_id: str
    response: Response
    verification: Optional[VerificationResult]
    plan_graph: Optional[PlanGraph]
    delegation_decisions: List[DelegationDecision] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
