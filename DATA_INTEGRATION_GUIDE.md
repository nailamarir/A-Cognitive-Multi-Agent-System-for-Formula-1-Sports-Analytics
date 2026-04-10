# Data Integration Guide

## Overview

This guide explains how the evaluation framework integrates with the existing [f1-smart-assistant](https://github.com/albatoolAtm/f1-smart-assistant) repository data.

## Real Data Integrated ✅

The integration script has successfully converted the following data from the f1-smart-assistant repository:

### 1. Labeled Sentiment Comments
**Source**: `f1-smart-assistant/data/f1_labeled_comments.json`
- **Total samples**: 30 labeled comments (positive, negative, neutral)
- **English samples**: 24
- **Arabic samples**: 6
- **Dialects identified**: Gulf, MSA (Modern Standard Arabic)
- **Use case**: Sentiment accuracy evaluation

### 2. Race Calendar
**Source**: `f1-smart-assistant/app/race_calendar.json`
- **2025 F1 Season**: 24 races
- **Drivers**: 5 current F1 drivers (Hamilton, Verstappen, Leclerc, Pérez, Russell)
- **Tracks**: 4 Middle Eastern circuits (Jeddah, Bahrain, Abu Dhabi, Monaco)
- **Use case**: Temporal Q&A, knowledge retrieval

### 3. Knowledge Passages
**Source**: `f1-smart-assistant/app/models/passages.json`
- **Total passages**: 3 F1 knowledge passages
- **Topics**: Pit strategies, tire degradation, lap times
- **Use case**: RAG-based factual Q&A

### 4. Telemetry Data
**Source**: `f1-smart-assistant/app/models/telemetry_embeddings.json`
- **Driver**: Hamilton (#44)
- **Lap data**: Lap 30 tire temperature analysis
- **Use case**: Telemetry-based queries

## Converted Data Structure

### Test Queries (9 queries)
Located: `data/test_queries.json`

```json
[
  {
    "id": "sentiment_001",
    "text": "Max's last overtake was incredible, what a driver!",
    "type": "sentiment",
    "language": "en",
    "ground_truth": "positive"
  },
  {
    "id": "qa_race_000",
    "text": "When is the Australian Grand Prix?",
    "type": "temporal",
    "language": "en",
    "ground_truth": "2025-03-16"
  }
]
```

**Query Types:**
- Sentiment: 30 queries (24 English, 6 Arabic)
- Temporal (calendar): 5 queries
- Knowledge (drivers): 5 queries
- Knowledge (tracks): 4 queries

### Training Queries (35 queries)
Located: `data/train_queries.json`

Used for training the contextual bandit collaboration policy.

### Knowledge Base
Located: `data/knowledge_base.json`

```json
{
  "passages": [
    {
      "source": "drivers_database",
      "content": "Lewis Hamilton (#44, HAM) drives for Mercedes...",
      "score": 0.95
    }
  ],
  "calendar": [
    {
      "source": "race_calendar",
      "content": "Australian Grand Prix is scheduled for 2025-03-16...",
      "score": 0.95
    }
  ],
  "telemetry": [
    {
      "source": "telemetry_system",
      "content": "Tyre temps rising quickly at lap 29-30",
      "score": 0.9
    }
  ]
}
```

**Total Evidence Items:**
- Passages: 12 (includes drivers, tracks, general F1 knowledge)
- Calendar entries: 24 (full 2025 F1 season)
- Telemetry entries: 1 (Hamilton lap 30 data)

### Arabic Sentiment Dataset
Located: `data/arabic_f1_sentiment.json`

```json
[
  {
    "id": "ar_sent_001",
    "text": "احب سباقات الفورمولا 1 خصوصاً لما يكون في منافسة قوية على المركز الأول.",
    "sentiment": "positive",
    "dialect": "gulf",
    "code_switched": "monolingual",
    "sarcastic": false
  }
]
```

**Arabic Dataset Stats:**
- Total samples: 6 (from f1-smart-assistant)
- Dialects: Gulf (majority), MSA
- Code-switched: Some samples contain English F1 terms

## Data Statistics

| Metric | Count |
|--------|-------|
| Total Queries | 44 |
| Training Queries | 35 (80%) |
| Test Queries | 9 (20%) |
| Sentiment Queries | 30 |
| Arabic Queries | 6 |
| Knowledge Base Passages | 12 |
| Calendar Entries | 24 |
| Telemetry Entries | 1 |

## Running Experiments with Real Data

### Quick Test

```bash
cd /Users/nailamarir/VsCodeProjects/F1/agentf1_evaluation

# Activate environment
source venv/bin/activate

# Run experiments with integrated real data
python src/experiments/run_experiments.py
```

The experiment runner will automatically use:
- `data/train_queries.json` for training the collaboration policy
- `data/test_queries.json` for evaluation
- `data/knowledge_base.json` for RAG retrieval
- `data/arabic_f1_sentiment.json` for Arabic performance analysis

### Expected Results

With the real data, you should see:

**Sentiment Analysis:**
- Baseline accuracy: ~0.50-0.60 (no context)
- RAG-Only: ~0.65-0.75
- Full System: ~0.80-0.90

**Q&A (Temporal & Knowledge):**
- Baseline accuracy: ~0.40-0.50
- RAG-Only: ~0.70-0.80
- Full System: ~0.85-0.95

**Arabic Performance:**
- Expected gap: 10-15% lower than English
- Dialect variation: Gulf vs MSA performance difference

## Expanding the Dataset

### Option 1: Manual Annotation

To reach the paper's target of 500 Arabic samples:

1. Collect more Arabic F1 commentary from Twitter/X
2. Annotate for:
   - Sentiment (positive/neutral/negative)
   - Dialect (Gulf/Egyptian/MSA/Other)
   - Code-switching (monolingual/code-switched)
   - Sarcasm (yes/no)

3. Add to `data/arabic_f1_sentiment.json`

### Option 2: Synthetic Data Augmentation

Use the provided generator:

```bash
python scripts/generate_sample_data.py
```

This creates synthetic queries to supplement the real data.

### Option 3: Use Existing evaluate_sentiment.py

The f1-smart-assistant repo already has an evaluation script:

```bash
cd /Users/nailamarir/VsCodeProjects/f1-smart-assistant
python app/evaluate_sentiment.py
```

Output shows current sentiment model performance on the 30 labeled samples.

## Integration with Existing Agents

The evaluation framework can directly use agents from f1-smart-assistant:

```python
# In your agent implementation
import sys
sys.path.append('/Users/nailamarir/VsCodeProjects/f1-smart-assistant')

from app.agents.nlp_agent import analyze_sentiment
from app.agents.qa_agent import answer_question
from app.agents.calendar_agent import answer_calendar_question

# Wrap in BaseAgent interface
class F1SentimentAgent(BaseAgent):
    def process(self, query):
        result = analyze_sentiment(query.text, language=query.language)
        return Response(
            query_id=query.id,
            text=result["explanation"],
            agent_type=AgentType.SENTIMENT,
            confidence=result.get("confidence", 0.7),
            metadata={"label": result["label"]}
        )
```

## Data Quality Notes

### Strengths
✅ Real F1 data from actual repository
✅ Bilingual (English + Arabic)
✅ Diverse query types (sentiment, temporal, knowledge)
✅ Ground truth labels for evaluation
✅ Pre-existing evaluation scripts

### Limitations
⚠️ Small dataset size (44 queries total)
⚠️ Limited Arabic samples (6 vs paper's target of 500)
⚠️ Minimal telemetry data (1 entry)
⚠️ Simple passages (3 knowledge passages)

### Recommendations

For paper-quality evaluation:
1. **Expand Arabic dataset** to 500 samples (per paper specification)
2. **Add more telemetry data** from FastF1 API
3. **Enrich knowledge base** with more F1 passages
4. **Create complex multi-hop queries** requiring plan decomposition
5. **Annotate difficulty levels** for queries

## Comparing with Paper Specifications

| Component | Paper Spec | Current | Status |
|-----------|-----------|---------|--------|
| Arabic sentiment samples | 500 | 6 | ⚠️ Need expansion |
| Dialects | 3 (Gulf, Egyptian, MSA) | 2 (Gulf, MSA) | ⚠️ Add Egyptian |
| Inter-annotator agreement | κ=0.74 | N/A | ⚠️ Need annotation |
| Code-switching ratio | 34% | ~17% | ⚠️ Need more samples |
| Sarcasm samples | 12% | 0% | ⚠️ Need annotation |
| F1 Q&A dataset | 500+ queries | 44 queries | ⚠️ Need expansion |
| Knowledge passages | Large KB | 12 passages | ⚠️ Need expansion |

## Next Steps

1. ✅ **Real data integrated** - You now have working test/train splits
2. 🔄 **Run baseline experiments** - Test the framework with real data
3. 📊 **Analyze results** - See what accuracy you get with current data
4. 📈 **Expand dataset** - Scale to paper specifications
5. 🎯 **Full evaluation** - Run all 5 ablation configurations

## Quick Commands

```bash
# Re-integrate data (if f1-smart-assistant data changes)
python scripts/integrate_existing_data.py

# View integrated data
cat data/test_queries.json | jq
cat data/knowledge_base.json | jq

# Run experiments
python src/experiments/run_experiments.py

# Check results
ls results/
cat results/main_results_table.json | jq
```

## Contact

For questions about data integration:
- Check existing f1-smart-assistant: https://github.com/albatoolAtm/f1-smart-assistant
- Review evaluation script: `f1-smart-assistant/app/evaluate_sentiment.py`
