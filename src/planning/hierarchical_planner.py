"""Hierarchical Task Planner with Plan Graph Generation

Generates structured DAG plan graphs with evidence requirements
Based on Section IV-B of the paper
"""

from typing import List, Dict, Tuple, Optional
import openai
import os
import json

from ..utils.types import (
    Query, PlanGraph, PlanNode, AgentType, QueryType
)


class HierarchicalPlanner:
    """
    Hierarchical task planner that:
    1. Generates DAG plan graphs from queries
    2. Verifies plan completeness
    3. Assigns agents to subtasks with evidence requirements
    """

    def __init__(
        self,
        model: str = "gpt-4-turbo",
        min_capability_threshold: float = 0.3,
    ):
        """
        Args:
            model: LLM model for planning
            min_capability_threshold: τ_min for agent capability alignment (Eq. 5)
        """
        self.model = model
        self.min_capability_threshold = min_capability_threshold
        self.client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        # Agent capability registry R: A × T → [0, 1]
        self.capability_registry = self._initialize_capability_registry()

    def _initialize_capability_registry(self) -> Dict[Tuple[AgentType, QueryType], float]:
        """Initialize agent-task capability matrix"""

        registry = {
            # Sentiment agent
            (AgentType.SENTIMENT, QueryType.SENTIMENT): 0.95,
            (AgentType.SENTIMENT, QueryType.SUMMARY): 0.3,
            (AgentType.SENTIMENT, QueryType.FACTUAL_QA): 0.2,

            # Summary agent
            (AgentType.SUMMARY, QueryType.SUMMARY): 0.95,
            (AgentType.SUMMARY, QueryType.SENTIMENT): 0.4,
            (AgentType.SUMMARY, QueryType.FACTUAL_QA): 0.3,

            # QA agent
            (AgentType.QA, QueryType.FACTUAL_QA): 0.95,
            (AgentType.QA, QueryType.KNOWLEDGE): 0.8,
            (AgentType.QA, QueryType.TELEMETRY): 0.7,
            (AgentType.QA, QueryType.SUMMARY): 0.5,

            # Calendar agent
            (AgentType.CALENDAR, QueryType.TEMPORAL): 0.95,
            (AgentType.CALENDAR, QueryType.FACTUAL_QA): 0.6,

            # Telemetry agent
            (AgentType.TELEMETRY, QueryType.TELEMETRY): 0.95,
            (AgentType.TELEMETRY, QueryType.FACTUAL_QA): 0.7,

            # Knowledge agent
            (AgentType.KNOWLEDGE, QueryType.KNOWLEDGE): 0.95,
            (AgentType.KNOWLEDGE, QueryType.FACTUAL_QA): 0.8,
        }

        return registry

    def generate_plan(self, query: Query) -> PlanGraph:
        """
        Generate hierarchical plan graph (Eq. 3)

        Π = (V, E), V = {v_i = (task_i, a_i, e_i^exp, d_i)}

        Args:
            query: User query

        Returns:
            PlanGraph with nodes and edges
        """
        # Use LLM to decompose query into subtasks
        plan_json = self._decompose_query(query)

        # Parse into PlanGraph
        nodes = []
        edges = []

        for node_data in plan_json.get("nodes", []):
            node = PlanNode(
                task_id=node_data["task_id"],
                task_description=node_data["description"],
                assigned_agent=AgentType(node_data["agent"]),
                expected_evidence_type=node_data["evidence_type"],
                depth=node_data["depth"],
                dependencies=node_data.get("dependencies", []),
            )
            nodes.append(node)

        for edge_data in plan_json.get("edges", []):
            edges.append((edge_data["from"], edge_data["to"]))

        plan_graph = PlanGraph(
            query_id=query.id,
            nodes=nodes,
            edges=edges,
        )

        # Verify plan completeness
        completeness_checks = self._verify_plan_completeness(plan_graph, query)
        plan_graph.completeness_score = completeness_checks["score"]
        plan_graph.metadata["completeness_checks"] = completeness_checks

        return plan_graph

    def _decompose_query(self, query: Query) -> Dict:
        """Use LLM to decompose query into structured plan"""

        system_prompt = """You are an expert task planner for F1 question answering.
Decompose queries into hierarchical task graphs with clear dependencies.

Available agents:
- sentiment: Sentiment analysis
- summary: Text summarization
- qa: General question answering
- calendar: Race calendar and temporal queries
- telemetry: Racing telemetry and performance data
- knowledge: F1 facts (drivers, teams, circuits, regulations)

Evidence types:
- passage: Text passage from knowledge base
- telemetry_embedding: Telemetry data embedding
- calendar_entry: Race calendar entry
- fact: Structured fact from database"""

        example = """Example decomposition:

Query: "Why did Max pit early at Jeddah and how did it compare to his teammate's strategy?"

Plan:
{
  "nodes": [
    {
      "task_id": "t1",
      "description": "Retrieve Jeddah race context",
      "agent": "knowledge",
      "evidence_type": "passage",
      "depth": 1,
      "dependencies": []
    },
    {
      "task_id": "t2",
      "description": "Analyze Max tire degradation data",
      "agent": "telemetry",
      "evidence_type": "telemetry_embedding",
      "depth": 1,
      "dependencies": []
    },
    {
      "task_id": "t3",
      "description": "Analyze teammate tire degradation data",
      "agent": "telemetry",
      "evidence_type": "telemetry_embedding",
      "depth": 1,
      "dependencies": []
    },
    {
      "task_id": "t4",
      "description": "Compare pit strategies",
      "agent": "qa",
      "evidence_type": "passage",
      "depth": 2,
      "dependencies": ["t1", "t2", "t3"]
    }
  ],
  "edges": [
    {"from": "t1", "to": "t4"},
    {"from": "t2", "to": "t4"},
    {"from": "t3", "to": "t4"}
  ]
}"""

        user_prompt = f"""{example}

Now decompose this query:

Query: "{query.text}"
Language: {query.language}
Type: {query.query_type.value}

Provide the plan in the same JSON format:"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=1000,
                response_format={"type": "json_object"}
            )

            plan_json = json.loads(response.choices[0].message.content)
            return plan_json

        except Exception as e:
            print(f"Error decomposing query: {e}")
            # Fallback to single-step plan
            return {
                "nodes": [{
                    "task_id": "t1",
                    "description": query.text,
                    "agent": self._classify_query_type(query),
                    "evidence_type": "passage",
                    "depth": 1,
                    "dependencies": []
                }],
                "edges": []
            }

    def _classify_query_type(self, query: Query) -> str:
        """Simple heuristic to classify query type"""
        text_lower = query.text.lower()

        if any(kw in text_lower for kw in ["feel", "sentiment", "opinion", "think"]):
            return "sentiment"
        elif any(kw in text_lower for kw in ["summarize", "summary", "tldr"]):
            return "summary"
        elif any(kw in text_lower for kw in ["when", "next", "last", "date", "schedule"]):
            return "calendar"
        elif any(kw in text_lower for kw in ["lap time", "speed", "telemetry", "tyre", "tire"]):
            return "telemetry"
        elif any(kw in text_lower for kw in ["who", "driver", "team", "circuit", "track"]):
            return "knowledge"
        else:
            return "qa"

    def _verify_plan_completeness(
        self,
        plan: PlanGraph,
        query: Query
    ) -> Dict[str, any]:
        """
        Verify plan completeness (Section IV-B.2)

        Checks:
        1. Evidence coverage (Eq. 4)
        2. Agent capability alignment (Eq. 5)
        3. DAG validity (Eq. 6)
        """
        checks = {
            "score": 0.0,
            "evidence_coverage": False,
            "capability_alignment": False,
            "dag_validity": plan.is_valid,
            "issues": []
        }

        # Check 1: Evidence coverage (Eq. 4)
        # Every leaf node must trace to evidence source
        leaf_nodes = [
            n for n in plan.nodes
            if not any(edge[0] == n.task_id for edge in plan.edges)
        ]

        evidence_coverage = True
        for leaf in leaf_nodes:
            # Check if any ancestor has evidence
            has_evidence = self._has_evidence_ancestor(leaf, plan)
            if not has_evidence:
                evidence_coverage = False
                checks["issues"].append(
                    f"Leaf node {leaf.task_id} has no evidence source"
                )

        checks["evidence_coverage"] = evidence_coverage

        # Check 2: Agent capability alignment (Eq. 5)
        capability_alignment = True
        for node in plan.nodes:
            capability = self.capability_registry.get(
                (node.assigned_agent, query.query_type),
                0.0
            )
            if capability < self.min_capability_threshold:
                capability_alignment = False
                checks["issues"].append(
                    f"Node {node.task_id}: agent {node.assigned_agent.value} "
                    f"has low capability ({capability:.2f}) for task"
                )

        checks["capability_alignment"] = capability_alignment

        # Compute overall completeness score
        score = 0.0
        if checks["dag_validity"]:
            score += 0.4
        if evidence_coverage:
            score += 0.3
        if capability_alignment:
            score += 0.3

        checks["score"] = score

        return checks

    def _has_evidence_ancestor(self, node: PlanNode, plan: PlanGraph) -> bool:
        """Check if node or its ancestors have evidence"""

        if node.expected_evidence_type != "":
            return True

        # Check ancestors recursively
        for edge in plan.edges:
            if edge[1] == node.task_id:  # Find parent
                parent = next((n for n in plan.nodes if n.task_id == edge[0]), None)
                if parent and self._has_evidence_ancestor(parent, plan):
                    return True

        return False

    def should_replan(self, plan: PlanGraph, threshold: float = 0.7) -> bool:
        """Determine if plan needs to be regenerated"""
        return plan.completeness_score < threshold
