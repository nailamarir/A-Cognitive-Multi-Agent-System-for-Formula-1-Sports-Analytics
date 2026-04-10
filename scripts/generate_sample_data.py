"""Generate sample datasets for testing the evaluation framework"""

import json
import os
from pathlib import Path


def generate_sample_queries(num_samples=50):
    """Generate sample F1 queries"""

    queries = []

    # Sentiment queries
    sentiment_samples = [
        {"text": "Max Verstappen drove brilliantly in Jeddah!", "type": "sentiment", "language": "en"},
        {"text": "Disappointed with Ferrari's strategy today", "type": "sentiment", "language": "en"},
        {"text": "أداء رائع من لويس هاميلتون", "type": "sentiment", "language": "ar"},
    ]

    # Factual Q&A
    factual_samples = [
        {"text": "Who won the 2023 Monaco Grand Prix?", "type": "factual_qa", "language": "en"},
        {"text": "What is the top speed at Monza?", "type": "factual_qa", "language": "en"},
        {"text": "How many world championships has Hamilton won?", "type": "factual_qa", "language": "en"},
    ]

    # Temporal queries
    temporal_samples = [
        {"text": "When is the next race?", "type": "temporal", "language": "en"},
        {"text": "What was the date of the last Saudi GP?", "type": "temporal", "language": "en"},
    ]

    # Telemetry queries
    telemetry_samples = [
        {"text": "What were Verstappen's lap times in Q3?", "type": "telemetry", "language": "en"},
        {"text": "Compare tire degradation between soft and medium compounds", "type": "telemetry", "language": "en"},
    ]

    all_samples = sentiment_samples + factual_samples + temporal_samples + telemetry_samples

    for i in range(num_samples):
        sample = all_samples[i % len(all_samples)]

        query = {
            "id": f"q{i:03d}",
            "text": sample["text"],
            "type": sample["type"],
            "language": sample["language"],
            "ground_truth": f"Sample ground truth for query {i}",
            "metadata": {
                "dataset": "synthetic",
                "category": sample["type"],
            }
        }
        queries.append(query)

    return queries


def generate_knowledge_base():
    """Generate sample F1 knowledge base"""

    kb = {
        "passages": [
            {
                "source": "f1_stats",
                "content": "Max Verstappen won the 2023 Monaco Grand Prix with a dominant performance.",
                "score": 0.95,
                "metadata": {"year": 2023, "race": "Monaco"}
            },
            {
                "source": "f1_stats",
                "content": "Lewis Hamilton has won 7 Formula 1 World Championships (2008, 2014, 2015, 2017, 2018, 2019, 2020).",
                "score": 0.98,
                "metadata": {"driver": "Hamilton"}
            },
            {
                "source": "circuits",
                "content": "Monza is known as the Temple of Speed with cars reaching over 360 km/h on the main straight.",
                "score": 0.92,
                "metadata": {"circuit": "Monza"}
            },
            {
                "source": "regulations",
                "content": "DRS (Drag Reduction System) can only be used in designated zones when a car is within 1 second of the car ahead.",
                "score": 0.90,
                "metadata": {"topic": "technical"}
            },
            {
                "source": "history",
                "content": "Formula 1 was founded in 1950 with the first championship race held at Silverstone.",
                "score": 0.85,
                "metadata": {"topic": "history"}
            },
        ],
        "telemetry": [
            {
                "source": "telemetry_2023",
                "content": "Verstappen Q3 lap times: 1:29.708, 1:29.439, 1:28.987",
                "score": 0.88,
                "metadata": {"session": "qualifying", "year": 2023}
            },
            {
                "source": "telemetry_analysis",
                "content": "Soft compound tires degrade 0.2s per lap faster than medium compound at high-temperature tracks.",
                "score": 0.87,
                "metadata": {"topic": "tires"}
            },
        ],
        "calendar": [
            {
                "source": "f1_calendar_2024",
                "content": "Saudi Arabian Grand Prix: March 9, 2024, Jeddah Corniche Circuit",
                "score": 0.99,
                "metadata": {"race": "Saudi Arabia", "year": 2024}
            },
            {
                "source": "f1_calendar_2024",
                "content": "Monaco Grand Prix: May 26, 2024, Circuit de Monaco",
                "score": 0.99,
                "metadata": {"race": "Monaco", "year": 2024}
            },
        ],
    }

    return kb


def generate_arabic_sentiment_dataset():
    """Generate Arabic F1 sentiment dataset (500 samples)"""

    sentiments = ["positive", "neutral", "negative"]
    dialects = ["gulf", "egyptian", "msa"]

    samples = []

    # Sample texts by sentiment and dialect
    templates = {
        "positive": {
            "gulf": [
                "ماشاء الله على فيرشتابن، أداء خيالي",
                "wayed zein السباق اليوم",
            ],
            "egyptian": [
                "أداء tohfa من هاميلتون",
                "السباق كان حلو جداً",
            ],
            "msa": [
                "أداء رائع في السباق",
                "فوز مستحق للسائق",
            ],
        },
        "negative": {
            "gulf": [
                "السباق mub zein اليوم",
                "استراتيجية فاشلة",
            ],
            "egyptian": [
                "الأداء كان wehesh",
                "السباق mish kwayes",
            ],
            "msa": [
                "أداء مخيب للآمال",
                "نتيجة سيئة",
            ],
        },
        "neutral": {
            "gulf": [
                "السباق كان عادي",
                "نتيجة متوقعة",
            ],
            "egyptian": [
                "ماشي الحال",
                "عادي السباق",
            ],
            "msa": [
                "السباق انتهى بنتيجة متوسطة",
                "الأداء كان مقبولاً",
            ],
        },
    }

    sample_id = 0
    for sentiment in sentiments:
        for dialect in dialects:
            for template in templates[sentiment][dialect]:
                for i in range(30):  # 30 variations each
                    sample = {
                        "id": f"ar_sent_{sample_id:03d}",
                        "text": template,
                        "sentiment": sentiment,
                        "dialect": dialect,
                        "code_switched": "code-switched" if any(eng in template for eng in ["wayed", "tohfa", "wehesh", "mub", "mish"]) else "monolingual",
                        "sarcastic": False,  # Can be annotated later
                        "metadata": {
                            "annotator_confidence": 0.9,
                        }
                    }
                    samples.append(sample)
                    sample_id += 1

                    if sample_id >= 500:
                        break
                if sample_id >= 500:
                    break
            if sample_id >= 500:
                break
        if sample_id >= 500:
            break

    return samples


def main():
    """Generate all sample datasets"""

    # Create data directory
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    print("Generating sample datasets...")

    # 1. Generate queries
    print("  - Generating queries...")
    train_queries = generate_sample_queries(100)
    test_queries = generate_sample_queries(50)

    with open(data_dir / "train_queries.json", "w", encoding="utf-8") as f:
        json.dump(train_queries, f, indent=2, ensure_ascii=False)

    with open(data_dir / "test_queries.json", "w", encoding="utf-8") as f:
        json.dump(test_queries, f, indent=2, ensure_ascii=False)

    print(f"    ✓ Created {len(train_queries)} training queries")
    print(f"    ✓ Created {len(test_queries)} test queries")

    # 2. Generate knowledge base
    print("  - Generating knowledge base...")
    kb = generate_knowledge_base()

    with open(data_dir / "knowledge_base.json", "w", encoding="utf-8") as f:
        json.dump(kb, f, indent=2, ensure_ascii=False)

    total_evidence = sum(len(v) for v in kb.values())
    print(f"    ✓ Created knowledge base with {total_evidence} evidence items")

    # 3. Generate Arabic sentiment dataset
    print("  - Generating Arabic sentiment dataset...")
    arabic_samples = generate_arabic_sentiment_dataset()

    with open(data_dir / "arabic_f1_sentiment.json", "w", encoding="utf-8") as f:
        json.dump(arabic_samples, f, indent=2, ensure_ascii=False)

    print(f"    ✓ Created {len(arabic_samples)} Arabic sentiment samples")

    print("\n✓ All sample datasets generated successfully!")
    print(f"\nDatasets saved to: {data_dir.absolute()}")
    print("\nNext steps:")
    print("  1. Review the generated data in data/")
    print("  2. Run experiments: python src/experiments/run_experiments.py")


if __name__ == "__main__":
    main()
