# AgentF1 Experimental Evaluation Framework

This repository implements the experimental evaluation framework for the paper **"A Cognitive Multi-Agent System for Verified Multilingual Sports Analytics"**.

## Project Structure

```
agentf1_evaluation/
├── src/
│   ├── agents/           # Domain agents (Sentiment, QA, Calendar, Telemetry, Knowledge, Summary)
│   ├── collaboration/    # Contextual bandit-based collaboration protocol
│   ├── planning/         # Hierarchical task planner with plan graphs
│   ├── verification/     # Critic-as-Teacher module
│   ├── metrics/          # All evaluation metrics
│   ├── experiments/      # Experiment runners for all ablation studies
│   ├── data/            # Dataset loaders and processors
│   └── utils/           # Helper functions
├── configs/             # Experiment configurations
├── results/             # Experimental results and visualizations
└── notebooks/           # Analysis notebooks
```

## Key Components

### 1. Five Ablation Configurations
- **Baseline**: Single GPT-4 prompt, no retrieval, no agents
- **RAG-Only**: GPT-4 with retrieval, single agent
- **Multi-Agent-Fixed**: Full agent ensemble with hand-crafted thresholds
- **Multi-Agent-Learned**: Learned collaboration via contextual bandit (no Critic)
- **Full System**: Everything (learned collaboration + hierarchical planner + Critic-as-Teacher)

### 2. Metrics Implemented
- **Response Quality**: Sentiment accuracy, Q&A accuracy, factual correctness
- **Hallucination**: Hallucination rate, verification precision/recall
- **Planning**: Plan completeness rate, average plan depth, replanning frequency
- **Collaboration**: Delegation frequency, delegation success rate, policy entropy
- **Calibration**: Expected Calibration Error (ECE)
- **Efficiency**: End-to-end latency, tokens consumed per query
- **Arabic-English Gap**: Performance gap across all metrics

### 3. Core Innovations
- Learning-based collaboration (contextual bandit)
- Hierarchical task planner (DAG plan graphs)
- Critic-as-Teacher (closed-loop verification)
- Semantic entropy for hallucination detection

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

## Usage

### Run Full Experimental Evaluation
```bash
python src/experiments/run_all_experiments.py
```

### Run Specific Ablation Study
```bash
# Run baseline only
python src/experiments/run_baseline.py

# Run full system
python src/experiments/run_full_system.py
```

### Generate Results Tables and Plots
```bash
python src/experiments/generate_results.py
```

## Experimental Setup

### Datasets
- F1 Q&A dataset (English and Arabic)
- Arabic F1 Sentiment Dataset (500 samples, 3 dialects)
- F1 Knowledge Base (drivers, teams, circuits, regulations)
- Telemetry data embeddings

### Implementation Details
- LLM: GPT-4-turbo for all agents
- Embedding model: paraphrase-multilingual-MiniLM-L12-v2
- Contextual bandit: ε-greedy with decaying exploration
- Semantic entropy: 10 sampled paraphrases per claim
- Verification threshold: ρ < 0.7 triggers revision

## Citation

```bibtex
@article{marir2025agentf1,
  title={A Cognitive Multi-Agent System for Verified Multilingual Sports Analytics},
  author={Marir, Naila and Moathen, Albatool and Alshareef, Sarah and Ishaq, Soumaya},
  journal={},
  year={2025}
}
```

## License

MIT License - See LICENSE file for details

## Authors

- Naila Marir (namarir@effatuniversity.edu.sa)
- Albatool Moathen
- Sarah Alshareef
- Soumaya Ishaq

Department of Computer Science, Effat University, Jeddah, Saudi Arabia
