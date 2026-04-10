"""
Integrate existing data from f1-smart-assistant repository
into the AgentF1 evaluation framework
"""

import json
import os
import shutil
from pathlib import Path


def load_f1_assistant_data():
    """Load all data from the existing f1-smart-assistant repository"""

    f1_assistant_path = Path("/Users/nailamarir/VsCodeProjects/f1-smart-assistant")

    data = {
        "race_calendar": None,
        "passages": None,
        "telemetry_embeddings": None,
        "labeled_comments": None,
    }

    # Load race calendar (drivers, tracks, schedule)
    calendar_path = f1_assistant_path / "app" / "race_calendar.json"
    if calendar_path.exists():
        with open(calendar_path, 'r', encoding='utf-8') as f:
            data["race_calendar"] = json.load(f)
        print(f"✓ Loaded race calendar with {len(data['race_calendar']['races'])} races")

    # Load text passages for RAG
    passages_path = f1_assistant_path / "app" / "models" / "passages.json"
    if passages_path.exists():
        with open(passages_path, 'r', encoding='utf-8') as f:
            data["passages"] = json.load(f)
        print(f"✓ Loaded {len(data['passages'])} knowledge passages")

    # Load telemetry embeddings
    telemetry_path = f1_assistant_path / "app" / "models" / "telemetry_embeddings.json"
    if telemetry_path.exists():
        with open(telemetry_path, 'r', encoding='utf-8') as f:
            data["telemetry_embeddings"] = json.load(f)
        print(f"✓ Loaded telemetry embeddings")

    # Load labeled sentiment comments
    comments_path = f1_assistant_path / "data" / "f1_labeled_comments.json"
    if comments_path.exists():
        with open(comments_path, 'r', encoding='utf-8') as f:
            data["labeled_comments"] = json.load(f)
        print(f"✓ Loaded {len(data['labeled_comments'])} labeled sentiment comments")

    return data


def convert_to_evaluation_format(f1_data):
    """Convert f1-smart-assistant data to evaluation framework format"""

    # 1. Convert labeled comments to query format
    queries = []
    for idx, comment in enumerate(f1_data["labeled_comments"]):
        # Detect language
        import re
        is_arabic = bool(re.search(r"[\u0600-\u06FF]", comment["text"]))

        query = {
            "id": f"sentiment_{idx:03d}",
            "text": comment["text"],
            "type": "sentiment",
            "language": "ar" if is_arabic else "en",
            "ground_truth": comment["label"],
            "metadata": {
                "dataset": "f1_labeled_comments",
                "source": "github"
            }
        }
        queries.append(query)

    print(f"✓ Converted {len(queries)} sentiment queries")

    # 2. Generate Q&A queries from race calendar
    drivers = f1_data["race_calendar"].get("drivers", [])
    races = f1_data["race_calendar"].get("races", [])
    tracks = f1_data["race_calendar"].get("tracks", [])

    qa_queries = []

    # Driver questions
    for idx, driver in enumerate(drivers[:5]):  # Limit to 5 for testing
        qa_queries.append({
            "id": f"qa_driver_{idx:03d}",
            "text": f"What team does {driver['name']} drive for?",
            "type": "knowledge",
            "language": "en",
            "ground_truth": driver["team"],
            "metadata": {"category": "driver_info"}
        })

    # Race calendar questions
    for idx, race in enumerate(races[:5]):  # Limit to 5
        qa_queries.append({
            "id": f"qa_race_{idx:03d}",
            "text": f"When is the {race['name']}?",
            "type": "temporal",
            "language": "en",
            "ground_truth": race["date"],
            "metadata": {"category": "calendar"}
        })

    # Track questions
    for idx, track in enumerate(tracks):
        qa_queries.append({
            "id": f"qa_track_{idx:03d}",
            "text": f"How long is the {track['name']}?",
            "type": "knowledge",
            "language": "en",
            "ground_truth": f"{track['length_km']} km",
            "metadata": {"category": "track_info"}
        })

    queries.extend(qa_queries)
    print(f"✓ Generated {len(qa_queries)} Q&A queries")

    # 3. Convert passages to knowledge base format
    knowledge_base = {
        "passages": [],
        "calendar": [],
        "telemetry": []
    }

    # Add text passages
    for passage in f1_data["passages"]:
        knowledge_base["passages"].append({
            "source": passage.get("source", "unknown"),
            "content": passage["text"],
            "score": 0.8,
            "metadata": {}
        })

    # Add race calendar as evidence
    for race in races:
        knowledge_base["calendar"].append({
            "source": "race_calendar",
            "content": f"{race['name']} is scheduled for {race['date']} at {race['location']}, {race['city']}, {race['country']}.",
            "score": 0.95,
            "metadata": race
        })

    # Add driver info as evidence
    for driver in drivers:
        knowledge_base["passages"].append({
            "source": "drivers_database",
            "content": f"{driver['name']} (#{driver['number']}, {driver['code']}) drives for {driver['team']} and represents {driver['country']}.",
            "score": 0.95,
            "metadata": driver
        })

    # Add track info as evidence
    for track in tracks:
        knowledge_base["passages"].append({
            "source": "tracks_database",
            "content": f"The {track['name']} in {track['city']}, {track['country']} hosts the {track['grand_prix']}. The circuit is {track['length_km']} km long with {track['laps']} laps.",
            "score": 0.95,
            "metadata": track
        })

    # Add telemetry data
    for driver_id, laps in f1_data["telemetry_embeddings"].items():
        for lap_data in laps:
            knowledge_base["telemetry"].append({
                "source": "telemetry_system",
                "content": lap_data["meta"]["summary"],
                "score": lap_data.get("score", 0.8),
                "metadata": {
                    "driver_id": driver_id,
                    "lap": lap_data["lap"]
                }
            })

    print(f"✓ Created knowledge base with {len(knowledge_base['passages'])} passages, "
          f"{len(knowledge_base['calendar'])} calendar entries, "
          f"{len(knowledge_base['telemetry'])} telemetry entries")

    return queries, knowledge_base


def create_arabic_sentiment_dataset(labeled_comments):
    """Create extended Arabic sentiment dataset for paper evaluation"""

    arabic_samples = []

    for idx, comment in enumerate(labeled_comments):
        # Check if Arabic
        import re
        if re.search(r"[\u0600-\u06FF]", comment["text"]):
            # Detect dialect (simple heuristic)
            text = comment["text"]

            if any(word in text for word in ["wayed", "ماشاء الله", "خصوصاً"]):
                dialect = "gulf"
            elif any(word in text for word in ["جداً", "كان"]):
                dialect = "msa"  # Modern Standard Arabic
            else:
                dialect = "mixed"

            # Check for code-switching
            has_english = bool(re.search(r"[a-zA-Z]+", text))

            sample = {
                "id": f"ar_sent_{idx:03d}",
                "text": text,
                "sentiment": comment["label"],
                "dialect": dialect,
                "code_switched": "code-switched" if has_english else "monolingual",
                "sarcastic": False,  # Would need manual annotation
                "metadata": {
                    "source": "f1_labeled_comments",
                    "annotator_confidence": 1.0
                }
            }
            arabic_samples.append(sample)

    print(f"✓ Extracted {len(arabic_samples)} Arabic sentiment samples")

    return arabic_samples


def save_integrated_data(queries, knowledge_base, arabic_samples):
    """Save converted data to evaluation framework"""

    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    # Split queries into train/test (80/20)
    split_idx = int(len(queries) * 0.8)
    train_queries = queries[:split_idx]
    test_queries = queries[split_idx:]

    # Save train queries
    with open(data_dir / "train_queries.json", 'w', encoding='utf-8') as f:
        json.dump(train_queries, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved {len(train_queries)} training queries")

    # Save test queries
    with open(data_dir / "test_queries.json", 'w', encoding='utf-8') as f:
        json.dump(test_queries, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved {len(test_queries)} test queries")

    # Save knowledge base
    with open(data_dir / "knowledge_base.json", 'w', encoding='utf-8') as f:
        json.dump(knowledge_base, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved knowledge base")

    # Save Arabic sentiment dataset
    with open(data_dir / "arabic_f1_sentiment.json", 'w', encoding='utf-8') as f:
        json.dump(arabic_samples, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved {len(arabic_samples)} Arabic sentiment samples")


def main():
    """Main integration process"""

    print("=" * 60)
    print("INTEGRATING F1 SMART ASSISTANT DATA")
    print("=" * 60)
    print()

    # Step 1: Load existing data
    print("Step 1: Loading data from f1-smart-assistant repository...")
    f1_data = load_f1_assistant_data()
    print()

    # Step 2: Convert to evaluation format
    print("Step 2: Converting to evaluation format...")
    queries, knowledge_base = convert_to_evaluation_format(f1_data)
    print()

    # Step 3: Create Arabic sentiment dataset
    print("Step 3: Creating Arabic sentiment dataset...")
    arabic_samples = create_arabic_sentiment_dataset(f1_data["labeled_comments"])
    print()

    # Step 4: Save all data
    print("Step 4: Saving integrated data...")
    save_integrated_data(queries, knowledge_base, arabic_samples)
    print()

    print("=" * 60)
    print("INTEGRATION COMPLETE!")
    print("=" * 60)
    print()
    print("Summary:")
    print(f"  • Total queries: {len(queries)}")
    print(f"  • Training queries: {int(len(queries) * 0.8)}")
    print(f"  • Test queries: {int(len(queries) * 0.2)}")
    print(f"  • Knowledge base passages: {len(knowledge_base['passages'])}")
    print(f"  • Calendar entries: {len(knowledge_base['calendar'])}")
    print(f"  • Telemetry entries: {len(knowledge_base['telemetry'])}")
    print(f"  • Arabic sentiment samples: {len(arabic_samples)}")
    print()
    print("Next steps:")
    print("  1. Review data in data/")
    print("  2. Run experiments: python src/experiments/run_experiments.py")
    print()


if __name__ == "__main__":
    main()
