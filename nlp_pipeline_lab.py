"""Demonstrate three NLP tasks with Hugging Face's pipeline abstraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from transformers import pipeline


RESULTS_FILE = Path(__file__).with_name("results.json")


def run_sentiment_analysis() -> list[dict[str, Any]]:
    """Classify sentiment, including deliberately difficult examples."""
    classifier = pipeline(
        task="sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    )
    texts = [
        "The workshop was clear, practical, and genuinely useful.",
        "The camera is excellent, but the battery is awful.",
        "Great, another update that deleted all my settings.",
    ]
    predictions = classifier(texts)
    return [
        {"input": text, "output": prediction}
        for text, prediction in zip(texts, predictions, strict=True)
    ]


def run_zero_shot_classification() -> list[dict[str, Any]]:
    """Assign labels without training a task-specific classifier."""
    classifier = pipeline(
        task="zero-shot-classification",
        model="facebook/bart-large-mnli",
    )
    examples = [
        {
            "text": "The central bank raised interest rates again.",
            "labels": ["economics", "sports", "technology"],
        },
        {
            "text": "Apple released a lighter laptop for students.",
            "labels": ["fruit", "technology", "education"],
        },
        {
            "text": "The striker's new contract is worth $80 million.",
            "labels": ["sports", "business", "politics"],
        },
    ]

    results: list[dict[str, Any]] = []
    for example in examples:
        prediction = classifier(
            example["text"],
            candidate_labels=example["labels"],
            multi_label=False,
        )
        results.append({"input": example, "output": prediction})
    return results


def run_text_generation() -> list[dict[str, Any]]:
    """Generate deterministic continuations for easier comparison."""
    generator = pipeline(task="text-generation", model="openai-community/gpt2")
    prompts = [
        "The scientist opened the mysterious box and discovered",
        "In the year 2050, the most important invention was",
        "The capital of Australia is",
    ]
    generation_options = {
        "max_new_tokens": 35,
        "do_sample": False,
        "pad_token_id": generator.tokenizer.eos_token_id,
    }
    predictions = generator(prompts, **generation_options)
    return [
        {"input": prompt, "output": prediction[0]["generated_text"]}
        for prompt, prediction in zip(prompts, predictions, strict=True)
    ]


def main() -> None:
    """Run all tasks and persist readable, reproducible results."""
    results = {
        "sentiment_analysis": run_sentiment_analysis(),
        "zero_shot_classification": run_zero_shot_classification(),
        "text_generation": run_text_generation(),
    }
    RESULTS_FILE.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved results to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
