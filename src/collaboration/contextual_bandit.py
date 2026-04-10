"""Learning-Based Collaboration Protocol using Contextual Bandits

Implements collaboration as policy learning (Section IV-E)
Based on Algorithm 1 in the paper
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

from ..utils.types import (
    AgentType, AgentState, Query, Response, DelegationDecision, Reward
)


class CollaborationPolicy(nn.Module):
    """
    Lightweight MLP for delegation policy (Eq. 11)

    π_θ(a_j | q, s_i) = softmax(f_θ(x_{i,q}, a_j))
    """

    def __init__(
        self,
        context_dim: int = 512,
        hidden_dim: int = 128,
        num_agents: int = 6,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_agents + 1),  # +1 for self-handle
        )

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            context: [batch_size, context_dim]

        Returns:
            logits: [batch_size, num_agents + 1]
        """
        return self.network(context)


class ContextualBanditCollaboration:
    """
    Contextual bandit for learning delegation policies

    Context (Eq. 10): x_{i,q} = [e_q; conf_i(q); ret_i(q); h_i; type(q)]
    Reward (Eq. 12): R = ρ(r) - β·Δt(a_j) - γ·I[halluc(r)]
    """

    def __init__(
        self,
        embedding_dim: int = 384,
        agent_types: List[AgentType] = None,
        beta_latency: float = 0.1,
        gamma_hallucination: float = 0.5,
        epsilon_init: float = 0.3,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.05,
        learning_rate: float = 0.001,
        replay_buffer_size: int = 10000,
        batch_size: int = 32,
    ):
        """
        Args:
            embedding_dim: Dimension of query embeddings
            agent_types: List of available agents
            beta_latency: Weight β for latency penalty
            gamma_hallucination: Weight γ for hallucination penalty
            epsilon_init: Initial exploration rate
            epsilon_decay: ε decay rate per episode
            epsilon_min: Minimum exploration rate
            learning_rate: Learning rate for policy optimization
            replay_buffer_size: Size of experience replay buffer
            batch_size: Batch size for policy updates
        """
        if agent_types is None:
            agent_types = list(AgentType)

        self.agent_types = agent_types
        self.num_agents = len(agent_types)
        self.beta = beta_latency
        self.gamma = gamma_hallucination

        # Exploration parameters
        self.epsilon = epsilon_init
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        # Context dimension (Eq. 10)
        # [query_emb, confidence, retrieval_quality, history_features, query_type_onehot]
        self.context_dim = embedding_dim + 1 + 1 + 10 + 6  # 384 + 1 + 1 + 10 + 6 = 402

        # Policy network
        self.policy = CollaborationPolicy(
            context_dim=self.context_dim,
            hidden_dim=128,
            num_agents=self.num_agents,
        )

        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)

        # Experience replay buffer
        self.replay_buffer = deque(maxlen=replay_buffer_size)
        self.batch_size = batch_size

        # Counterfactual contribution scores (Eq. 13)
        self.agent_contributions = {agent: [] for agent in agent_types}

        # Training statistics
        self.episode_count = 0

    def select_action(
        self,
        query: Query,
        source_agent: AgentType,
        agent_state: AgentState,
        query_embedding: np.ndarray,
    ) -> DelegationDecision:
        """
        Select delegation action using ε-greedy policy (Algorithm 1, line 2)

        Args:
            query: Current query
            source_agent: Agent making the decision
            agent_state: Current state of source agent
            query_embedding: Embedding of query text

        Returns:
            DelegationDecision with selected agent
        """
        # Construct context vector (Eq. 10)
        context = self._construct_context(
            query_embedding,
            agent_state,
            query.query_type,
        )

        # ε-greedy exploration
        is_exploration = np.random.rand() < self.epsilon

        if is_exploration:
            # Random exploration
            action_idx = np.random.randint(0, self.num_agents + 1)
        else:
            # Exploit learned policy
            with torch.no_grad():
                context_tensor = torch.FloatTensor(context).unsqueeze(0)
                logits = self.policy(context_tensor)
                probs = torch.softmax(logits, dim=-1)
                action_idx = torch.argmax(probs, dim=-1).item()

        # Map action index to agent
        if action_idx == 0:
            # Self-handle
            target_agent = None
            policy_prob = 0.0
        else:
            target_agent = self.agent_types[action_idx - 1]
            policy_prob = float(probs[0, action_idx]) if not is_exploration else (1.0 / (self.num_agents + 1))

        return DelegationDecision(
            source_agent=source_agent,
            target_agent=target_agent,
            context_features={
                "query_embedding": query_embedding.tolist(),
                "confidence": agent_state.confidence,
                "retrieval_quality": agent_state.retrieval_quality,
            },
            policy_probability=policy_prob,
            is_exploration=is_exploration,
        )

    def _construct_context(
        self,
        query_embedding: np.ndarray,
        agent_state: AgentState,
        query_type: "QueryType",
    ) -> np.ndarray:
        """
        Construct context vector (Eq. 10)

        x_{i,q} = [e_q; conf_i(q); ret_i(q); h_i; type(q)]
        """
        # Query embedding (384 dim)
        context = list(query_embedding[:384])  # Ensure fixed size

        # Agent confidence (1 dim)
        context.append(agent_state.confidence)

        # Retrieval quality (1 dim)
        context.append(agent_state.retrieval_quality)

        # Performance history features (10 dim)
        # Recent performance statistics
        hist = agent_state.performance_history[-100:] if agent_state.performance_history else []
        if hist:
            hist_features = [
                np.mean(hist),
                np.std(hist),
                np.min(hist),
                np.max(hist),
                len(hist) / 100.0,
                agent_state.reliability_score,
            ]
        else:
            hist_features = [0.5] * 6

        # Pad to 10 dimensions
        hist_features.extend([0.0] * (10 - len(hist_features)))
        context.extend(hist_features[:10])

        # Query type one-hot (6 dim)
        query_type_onehot = [0.0] * 6
        type_map = {
            "sentiment": 0, "summary": 1, "factual_qa": 2,
            "temporal": 3, "telemetry": 4, "knowledge": 5
        }
        if query_type.value in type_map:
            query_type_onehot[type_map[query_type.value]] = 1.0
        context.extend(query_type_onehot)

        return np.array(context, dtype=np.float32)

    def compute_reward(
        self,
        verification_confidence: float,
        latency: float,
        has_hallucination: bool,
    ) -> float:
        """
        Compute reward signal (Eq. 12)

        R(a_j, q) = ρ(r) - β·Δt(a_j) - γ·I[halluc(r)]

        Args:
            verification_confidence: ρ from Critic (0-1)
            latency: Response latency in seconds
            has_hallucination: Whether hallucination detected

        Returns:
            Total reward
        """
        reward = verification_confidence
        reward -= self.beta * latency
        reward -= self.gamma * (1.0 if has_hallucination else 0.0)

        return reward

    def store_experience(
        self,
        context: np.ndarray,
        action_idx: int,
        reward: float,
    ):
        """Store experience in replay buffer"""
        self.replay_buffer.append({
            "context": context,
            "action": action_idx,
            "reward": reward,
        })

    def update_policy(self):
        """
        Update policy parameters (Eq. 14)

        θ^(t+1) = θ^(t) + α∇_θ Σ R(a_j, q)·log π_θ(a_j | q, s_i)
        """
        if len(self.replay_buffer) < self.batch_size:
            return

        # Sample mini-batch
        indices = np.random.choice(len(self.replay_buffer), self.batch_size, replace=False)
        batch = [self.replay_buffer[i] for i in indices]

        # Prepare tensors
        contexts = torch.FloatTensor([exp["context"] for exp in batch])
        actions = torch.LongTensor([exp["action"] for exp in batch])
        rewards = torch.FloatTensor([exp["reward"] for exp in batch])

        # Normalize rewards
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

        # Forward pass
        logits = self.policy(contexts)
        log_probs = torch.log_softmax(logits, dim=-1)

        # Gather log probabilities of taken actions
        action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Policy gradient loss
        loss = -(action_log_probs * rewards).mean()

        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.optimizer.step()

        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        self.episode_count += 1

        return loss.item()

    def compute_counterfactual_contribution(
        self,
        agent: AgentType,
        with_agent_reward: float,
        without_agent_reward: float,
    ):
        """
        Compute counterfactual contribution (Eq. 13)

        R_cf(a_i) = E[R | a_i ∈ A] - E[R | a_i ∉ A]

        Args:
            agent: Agent to evaluate
            with_agent_reward: Reward when agent was involved
            without_agent_reward: Reward when agent was excluded
        """
        contribution = with_agent_reward - without_agent_reward
        self.agent_contributions[agent].append(contribution)

    def get_agent_contribution_score(self, agent: AgentType) -> float:
        """Get average counterfactual contribution for an agent"""
        if not self.agent_contributions[agent]:
            return 0.0
        return np.mean(self.agent_contributions[agent])

    def get_policy_entropy(self) -> float:
        """
        Compute policy entropy as convergence indicator

        High entropy = still exploring
        Low entropy = converged to deterministic policy
        """
        # Sample random contexts and compute entropy
        num_samples = 100
        random_contexts = torch.randn(num_samples, self.context_dim)

        with torch.no_grad():
            logits = self.policy(random_contexts)
            probs = torch.softmax(logits, dim=-1)
            entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1).mean()

        return float(entropy)

    def save_policy(self, path: str):
        """Save policy network"""
        torch.save({
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "episode_count": self.episode_count,
        }, path)

    def load_policy(self, path: str):
        """Load policy network"""
        checkpoint = torch.load(path)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.epsilon = checkpoint["epsilon"]
        self.episode_count = checkpoint["episode_count"]
