# AgentF1 Evaluation Framework - Quick Start Guide

This guide will help you set up and run the experimental evaluation for the AgentF1 paper.

## Installation

### 1. Clone and Setup Environment

```bash
cd /Users/nailamarir/VsCodeProjects/F1/agentf1_evaluation

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
# Copy example environment file
cp .env.example .env

# Edit .env and add your OpenAI API key
nano .env
```

Required:
- `OPENAI_API_KEY`: Your OpenAI API key (get from https://platform.openai.com/api-keys)

### 3. Prepare Data

You can either:
- **Option A**: Use the existing F1 smart assistant data from the cloned repo
- **Option B**: Create sample data using the provided generator (see below)

## Running Experiments

### Quick Test Run

```bash
# Run with dummy data (for testing setup)
python src/experiments/run_experiments.py
```

### Full Evaluation Run

```bash
# First, prepare your datasets
python scripts/prepare_datasets.py

# Run all five ablation studies
python src/experiments/run_experiments.py \
    --dataset data/test_queries.json \
    --knowledge-base data/knowledge_base.json \
    --output results/full_run

# Results will be saved to results/full_run/
```

## Understanding the Five Configurations

### 1. Baseline
- **What**: Single GPT-4 prompt, no retrieval, no agents
- **Purpose**: Lower bound performance
- **Expected**: Lowest accuracy, highest hallucination

### 2. RAG-Only
- **What**: GPT-4 with retrieval-augmented generation
- **Purpose**: Show value of grounding in knowledge
- **Expected**: Better than baseline, fewer hallucinations

### 3. Multi-Agent-Fixed
- **What**: Multiple specialized agents with hand-crafted routing rules
- **Purpose**: Show value of specialization
- **Expected**: Better accuracy on specialized tasks

### 4. Multi-Agent-Learned
- **What**: Learned collaboration via contextual bandit (no Critic)
- **Purpose**: Isolate impact of learning-based collaboration
- **Expected**: Better delegation, but still some hallucinations

### 5. Full System ⭐
- **What**: Learned collaboration + hierarchical planner + Critic-as-Teacher
- **Purpose**: Complete system with all innovations
- **Expected**: Best performance across all metrics

## Output Files

After running experiments, you'll find:

```
results/
├── main_results_table.json          # Table V-B from paper
├── collaboration_policy.pt          # Trained policy weights
├── baseline_detailed_results.json   # Per-query results
├── rag_only_detailed_results.json
├── multi_agent_fixed_detailed_results.json
├── multi_agent_learned_detailed_results.json
├── full_system_detailed_results.json
└── plots/                           # Visualization plots
    ├── reward_convergence.pdf
    ├── calibration_over_time.pdf
    ├── semantic_entropy_vs_hallucination.pdf
    └── ablation_comparison.pdf
```

## Key Metrics Explained

### Response Quality
- **sentiment_accuracy**: Accuracy on sentiment classification task
- **qa_accuracy**: F1 score on factual Q&A
- **factual_correctness**: % of claims verified as correct

### Hallucination
- **hallucination_rate**: % of responses with contradicted claims
- **verification_precision**: % of Critic flags that were real errors
- **verification_recall**: % of real errors caught by Critic

### Planning
- **plan_completeness_rate**: % of plans passing completeness check
- **average_plan_depth**: Average depth of task decomposition
- **replanning_frequency**: How often plans are rejected and regenerated

### Collaboration
- **delegation_frequency**: Average number of inter-agent delegations per query
- **delegation_success_rate**: % of delegations that improved response quality
- **policy_entropy**: Measure of policy convergence (lower = more converged)

### Calibration
- **expected_calibration_error (ECE)**: Alignment between confidence and accuracy
  - Lower is better
  - ECE < 0.1 is well-calibrated

### Efficiency
- **average_latency**: Mean response time in seconds
- **tokens_per_query**: Average tokens consumed per query

## Expected Results

Based on the paper's hypothesis, you should see:

| Metric | Baseline | RAG-Only | Fixed | Learned | **Full** |
|--------|----------|----------|-------|---------|----------|
| QA Accuracy | 0.45 | 0.62 | 0.71 | 0.76 | **0.83** |
| Hallucination Rate | 0.35 | 0.22 | 0.18 | 0.15 | **0.08** |
| ECE | 0.25 | 0.20 | 0.18 | 0.14 | **0.09** |
| Latency (s) | 1.2 | 1.8 | 2.3 | 2.5 | **2.7** |

The **Full System** should:
✓ Achieve highest accuracy and correctness
✓ Have lowest hallucination rate
✓ Be best calibrated (lowest ECE)
✓ Trade slightly higher latency for significantly better quality

## Analyzing Results

### Generate Summary Report

```python
from src.experiments.run_experiments import ExperimentRunner
from src.metrics.evaluation_metrics import EvaluationMetrics

# Load results
metrics = EvaluationMetrics()
# ... load experiment results ...

# Generate comparison table
table = metrics.generate_comparison_table()
print(table)
```

### Visualize Results

```bash
# Generate all plots
python scripts/generate_visualizations.py --results results/
```

## Troubleshooting

### Out of Memory Errors
- Reduce `num_training_episodes` in config (default: 200)
- Reduce batch size for policy updates
- Use smaller embedding model

### API Rate Limits
- Add delays between API calls
- Reduce number of test queries
- Use caching for repeated queries

### Low Accuracy
- Check that knowledge base is properly loaded
- Verify OpenAI API key is working
- Ensure sufficient training episodes for learned policy

## Next Steps

1. **Reproduce Paper Results**: Run on full test set (500+ queries)
2. **Add Arabic Evaluation**: Test on Arabic F1 sentiment dataset
3. **Ablation Studies**: Run focused studies on specific components
4. **Custom Agents**: Implement remaining domain agents (Summary, Calendar, etc.)

## Citation

If you use this framework, please cite:

```bibtex
@article{marir2025agentf1,
  title={A Cognitive Multi-Agent System for Verified Multilingual Sports Analytics},
  author={Marir, Naila and Moathen, Albatool and Alshareef, Sarah and Ishaq, Soumaya},
  year={2025}
}
```

## Support

For issues or questions:
- GitHub Issues: [your-repo]/issues
- Email: namarir@effatuniversity.edu.sa
