# AgentF1 System Architecture

## High-Level Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         USER QUERY                              │
│                    "Why did Max pit early?"                     │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    PLANNING LAYER                               │
│                                                                 │
│  ┌───────────────────────────────────────────────────────────┐ │
│  │ Hierarchical Task Planner                                 │ │
│  │  • Decompose query → Plan Graph (DAG)                    │ │
│  │  • Assign agents to subtasks                             │ │
│  │  • Specify evidence requirements                         │ │
│  │  • Verify completeness (Eq. 4, 5, 6)                    │ │
│  └───────────────────────────────────────────────────────────┘ │
└────────────────────────────┬────────────────────────────────────┘
                             │ Plan Graph Π
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    EXECUTION LAYER                              │
│                                                                 │
│  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐  │
│  │Sentimnt│  │Summary │  │  Q&A   │  │Calendar│  │Telemetry│  │
│  │ Agent  │  │ Agent  │  │ Agent  │  │ Agent  │  │  Agent  │  │
│  └───┬────┘  └───┬────┘  └───┬────┘  └───┬────┘  └───┬────┘  │
│      │           │           │           │           │         │
│      │         ┌─┴───────────┴───────────┴───────────┴─┐      │
│      │         │    Knowledge Agent + RAG              │      │
│      │         │  • Retrieve evidence                  │      │
│      │         │  • Cross-lingual embeddings           │      │
│      │         └──────────────────────────────────────┘      │
└──────┼──────────────────────────────────────────────────────────┘
       │ Delegation via Contextual Bandit
       ▼
┌─────────────────────────────────────────────────────────────────┐
│                    LEARNING LAYER                               │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ Collaboration Policy (Contextual Bandit)                 │  │
│  │                                                          │  │
│  │  Context (Eq. 10):                                      │  │
│  │    x = [query_emb, confidence, retrieval_quality,       │  │
│  │         history, query_type]                            │  │
│  │                                                          │  │
│  │  Policy (Eq. 11): π_θ(agent | context)                 │  │
│  │                                                          │  │
│  │  Reward (Eq. 12): R = ρ - β·latency - γ·hallucination  │  │
│  │                                                          │  │
│  │  Update (Eq. 14): Policy gradient                       │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ Critic-as-Teacher (Algorithm 2)                          │  │
│  │                                                          │  │
│  │  Stage 1: Extract claims (subject, predicate, object)   │  │
│  │  Stage 2: Generate verification questions               │  │
│  │  Stage 3: Match against knowledge base                  │  │
│  │  Stage 4: Compute semantic entropy                      │  │
│  │  Stage 5: Composite confidence ρ (Eq. 18)              │  │
│  │                                                          │  │
│  │  Feedback:                                              │  │
│  │    • Recalibrate confidence (Eq. 19)                   │  │
│  │    • Epistemic loss (Eq. 20)                           │  │
│  │    • Update reliability (Eq. 21)                       │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────────────┬────────────────────────────────────┘
                             │ Verified Response
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    MEMORY LAYER                                 │
│                                                                 │
│  ┌────────────────┐  ┌────────────────┐  ┌──────────────────┐ │
│  │ Working Memory │  │ Episodic Buffer│  │ Long-Term Memory │ │
│  │  • Current ctx │  │  • Conversation│  │  • Knowledge base│ │
│  │  • Active plan │  │    history     │  │  • Agent perf.   │ │
│  │  • Evidence    │  │  • User prefs  │  │  • Procedures    │ │
│  └────────────────┘  └────────────────┘  └──────────────────┘ │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
                    ┌────────────────┐
                    │ FINAL RESPONSE │
                    └────────────────┘
```

## Component Details

### 1. Hierarchical Task Planner

```
Input: Query q
Output: Plan Graph Π = (V, E)

Process:
1. LLM decomposes query into subtasks
2. Each node v_i = (task, agent, evidence_type, depth)
3. Edges represent dependencies
4. Completeness verification:
   ✓ Evidence coverage (all claims have sources)
   ✓ Agent capability (R(agent, task) ≥ τ_min)
   ✓ DAG validity (acyclic, connected)
5. If incomplete → replan
```

**Example Plan Graph:**
```
Query: "Why did Max pit early at Jeddah compared to teammate?"

  ┌─────────────────┐
  │ t1: Retrieve    │
  │ Jeddah context  │
  │ [Knowledge]     │
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
  │ t2: Max tire    │    │ t3: Teammate    │    │ t4: Race        │
  │ degradation     │    │ tire data       │    │ conditions      │
  │ [Telemetry]     │    │ [Telemetry]     │    │ [Knowledge]     │
  └────────┬────────┘    └────────┬────────┘    └────────┬────────┘
           │                      │                       │
           └──────────────────────┴───────────────────────┘
                                  │
                                  ▼
                         ┌─────────────────┐
                         │ t5: Compare &   │
                         │ synthesize      │
                         │ [Q&A]           │
                         └────────┬────────┘
                                  │
                                  ▼
                         ┌─────────────────┐
                         │ t6: Verify      │
                         │ claims          │
                         │ [Critic]        │
                         └─────────────────┘
```

### 2. Collaboration Policy (Contextual Bandit)

```
State Space:
  s = (agent_i, confidence, retrieval_quality, history, query_type)

Action Space:
  a ∈ {self-handle, delegate_to_j | j ∈ Agents}

Context Features (Eq. 10):
  x = [
    e_q           # Query embedding (384-dim)
    conf_i(q)     # Agent confidence (1-dim)
    ret_i(q)      # Retrieval quality (1-dim)
    h_i           # Performance history (10-dim)
    type(q)       # Query type one-hot (6-dim)
  ]
  Total: 402 dimensions

Policy Network:
  Input (402) → Linear(128) → ReLU → Dropout(0.2) →
  Linear(128) → ReLU → Dropout(0.2) →
  Linear(7)  # 6 agents + self-handle
  → Softmax

Reward Function (Eq. 12):
  R = ρ(r)              # Verification confidence [0, 1]
    - β · Δt(a_j)       # Latency penalty (β = 0.1)
    - γ · I[halluc(r)]  # Hallucination penalty (γ = 0.5)

Learning:
  • ε-greedy exploration (ε starts at 0.3, decays to 0.05)
  • Experience replay buffer (size 10,000)
  • Mini-batch policy gradient (batch size 32)
  • Adam optimizer (lr = 0.001)
```

### 3. Critic-as-Teacher Verification Pipeline

```
┌──────────────────────────────────────────────────────────────┐
│ Input: Response r, Knowledge Base K                          │
└────────────────────────┬─────────────────────────────────────┘
                         │
         ┌───────────────┴───────────────┐
         │ Stage 1: Claim Extraction     │
         │   (subject, predicate, object)│
         └───────────────┬───────────────┘
                         │ Claims C = {c_1, ..., c_n}
                         │
                         ▼
         ┌───────────────────────────────────────┐
         │ For each claim c_i:                   │
         │                                       │
         │  ┌─────────────────────────────────┐ │
         │  │ Stage 2: Verification Question  │ │
         │  │   "Is it true that [claim]?"    │ │
         │  └──────────────┬──────────────────┘ │
         │                 │                     │
         │                 ▼                     │
         │  ┌─────────────────────────────────┐ │
         │  │ Stage 3: Evidence Matching      │ │
         │  │   Status: v/p/u/x               │ │
         │  └──────────────┬──────────────────┘ │
         │                 │                     │
         │                 ▼                     │
         │  ┌─────────────────────────────────┐ │
         │  │ Stage 4: Semantic Entropy       │ │
         │  │   SE(c_i) via paraphrases      │ │
         │  └──────────────┬──────────────────┘ │
         │                 │                     │
         └─────────────────┼─────────────────────┘
                           │ Counters: n_v, n_p, n_u, n_x
                           │ Total SE
                           ▼
         ┌─────────────────────────────────────┐
         │ Stage 5: Composite Confidence (ρ)  │
         │                                     │
         │  ρ = [n_v + 0.5·n_p]  ·  [1 - n_x]  │
         │      ────────────────     ────────  │
         │          n_total          n_total   │
         │                                     │
         │      ·  [1 - SE/SE_max]             │
         └────────────────┬────────────────────┘
                          │
                          ▼
         ┌─────────────────────────────────────┐
         │ Decision:                           │
         │                                     │
         │  if ρ < 0.7:                       │
         │    if n_x > 0:                     │
         │      → Targeted Revision           │
         │    elif n_u > n_v:                 │
         │      → Epistemic Hedging           │
         │    else:                           │
         │      → Escalate to human           │
         └────────────────┬────────────────────┘
                          │
                          ▼
         ┌─────────────────────────────────────┐
         │ Feedback to Agents:                 │
         │                                     │
         │  1. Confidence recalibration:       │
         │     c_i ← c_i + η(ρ - c_i)         │
         │                                     │
         │  2. Epistemic loss:                │
         │     L = L_task + λ(1 - ρ)          │
         │                                     │
         │  3. Reliability update:            │
         │     Rel(a_i) ← moving_avg(ρ)       │
         └─────────────────────────────────────┘
```

### 4. Semantic Entropy Computation

```
Input: Claim c, Query q
Output: Semantic Entropy SE(c | q)

Process:
1. Generate N paraphrases of the claim
   - Use LLM with varying temperature
   - Maintain factual equivalence

2. Embed all paraphrases
   - Use multilingual sentence transformer
   - Get 384-dim embeddings

3. Cluster by semantic similarity
   - DBSCAN with cosine distance
   - Groups: M equivalence classes

4. Compute entropy
   - P(class_i) = |class_i| / N
   - SE = -Σ P(class_i) · log P(class_i)

High SE → Many different meanings → Hallucination risk
Low SE → Consistent meaning → Reliable
```

### 5. Five Ablation Configurations

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. BASELINE                                                     │
│    ┌────────┐                                                   │
│    │  GPT-4 │ → Response                                        │
│    └────────┘                                                   │
│    No retrieval, no agents, no verification                     │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│ 2. RAG-ONLY                                                     │
│    ┌────────┐     ┌─────────┐                                  │
│    │Retrieve│ ──→ │  GPT-4  │ → Response                       │
│    └────────┘     └─────────┘                                  │
│    Single agent with retrieval, no multi-agent, no Critic      │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│ 3. MULTI-AGENT-FIXED                                            │
│                    ┌────────┐                                   │
│                    │ Router │ (if conf < 0.7 → delegate)        │
│                    └───┬────┘                                   │
│    ┌───────────────────┼───────────────────┐                   │
│    │                   │                   │                   │
│    ▼                   ▼                   ▼                   │
│ [Sentiment]        [Q&A]              [Summary]                │
│                                                                 │
│ Hand-crafted thresholds, no learning, no hierarchical planning  │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│ 4. MULTI-AGENT-LEARNED                                          │
│                                                                 │
│    ┌──────────────────────┐                                    │
│    │ Contextual Bandit    │ (learned delegation)               │
│    │ π_θ(agent | context) │                                    │
│    └──────────┬───────────┘                                    │
│               │                                                 │
│    ┌──────────┼──────────┐                                    │
│    ▼          ▼          ▼                                    │
│ [Agents....]                                                    │
│                                                                 │
│ Learned collaboration, NO Critic, NO hierarchical planning     │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│ 5. FULL SYSTEM ⭐                                               │
│                                                                 │
│    ┌──────────────────────┐                                    │
│    │ Hierarchical Planner │ → Plan Graph                       │
│    └──────────┬───────────┘                                    │
│               │                                                 │
│    ┌──────────┼──────────┐                                    │
│    │ Contextual Bandit    │ (learned delegation)               │
│    └──────────┬───────────┘                                    │
│               │                                                 │
│    ┌──────────┼──────────┐                                    │
│    ▼          ▼          ▼                                    │
│ [Agents....]                                                    │
│               │                                                 │
│               ▼                                                 │
│    ┌──────────────────────┐                                    │
│    │ Critic-as-Teacher    │ → Verified + Feedback              │
│    └──────────────────────┘                                    │
│                                                                 │
│ Everything: Learned + Planner + Critic + Closed-loop feedback  │
└─────────────────────────────────────────────────────────────────┘
```

## Data Flow Example

**Query**: "What's the sentiment about Hamilton's performance?"

```
1. Planning Layer:
   Generates plan: [Sentiment Analysis] → [Verify]

2. Execution Layer:
   Sentiment Agent processes query
   → "Positive: Great drive, solid performance"

3. Learning Layer:
   Collaboration Policy: Self-handle (confidence high)
   Critic-as-Teacher:
     • Extracts claim: "Hamilton drive was great"
     • Verifies against evidence
     • Computes SE = 0.3 (low uncertainty)
     • ρ = 0.85 (high confidence)
     • No revision needed

4. Feedback:
   • Sentiment Agent confidence: 0.7 → 0.73 (recalibrated)
   • Reliability score updated
   • Policy receives reward R = 0.85 - 0.1(1.2s) - 0 = 0.73

5. Response:
   "Positive: Hamilton delivered a great drive with solid performance."
   [Confidence: 0.85, Verified: ✓]
```

## Performance Expectations

Based on paper hypothesis:

| Metric | Baseline | RAG | Fixed | Learned | **Full** |
|--------|----------|-----|-------|---------|----------|
| Accuracy | 🔴 Low | 🟡 Med | 🟡 Med+ | 🟢 High | 🟢 Best |
| Hallucination | 🔴 High | 🟡 Med | 🟡 Med | 🟡 Low | 🟢 Lowest |
| Calibration (ECE) | 🔴 0.25 | 🟡 0.20 | 🟡 0.18 | 🟢 0.14 | 🟢 0.09 |
| Latency | 🟢 Fast | 🟢 Fast | 🟡 Med | 🟡 Med | 🔴 Slower |

**Key Insight**: Full System trades ~25% more latency for ~2x better accuracy and 4x fewer hallucinations.
