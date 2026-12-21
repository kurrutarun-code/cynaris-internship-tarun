"""Week 1 Day 1: Python fundamentals exercise for ML interns."""

from __future__ import annotations


def normalize(data: list[float | int]) -> list[float]:
    """Scale numeric values to the range [0, 1] using min-max normalization."""
    if not data:
        raise ValueError("Input list must not be empty.")
    min_val = min(data)
    max_val = max(data)
    if max_val == min_val:
        return [0.0 for _ in data]
    return [round((x - min_val) / (max_val - min_val), 4) for x in data]


def main() -> None:
    """Run all Day 1 Python fundamentals exercises."""
    print("=" * 60)
    print("WEEK 1 DAY 1 — PYTHON FUNDAMENTALS EXERCISE")
    print("=" * 60)

    # 1. Variables and data types
    name = "Cynaris AI Intern"
    batch = 2026
    accuracy = 0.947
    print("\n1. Variables & Data Types")
    print(f"   Welcome, {name} (Batch {batch})!")
    print(f"   Model Accuracy: {accuracy:.1%} ({accuracy:.3f})")
    print(
        f"   Types -> name: {type(name).__name__}, "
        f"batch: {type(batch).__name__}, accuracy: {type(accuracy).__name__}"
    )

    # 2. Lists and slicing
    scores = [85, 92, 78, 95, 88, 76, 91]
    top_three = sorted(scores, reverse=True)[:3]
    average_score = sum(scores) / len(scores)
    print("\n2. Lists & Slicing")
    print(f"   All scores       : {scores}")
    print(f"   First three      : {scores[:3]}")
    print(f"   Top three scores : {top_three}")
    print(f"   Average score    : {average_score:.2f}")

    # 3. Dictionary iteration
    student = {
        "name": "Intern",
        "week": 1,
        "completed": True,
    }
    print("\n3. Dictionary Iteration")
    for key, value in student.items():
        print(f"   {key:<10}: {value}")

    # 4. Min-max normalization
    normalized_scores = normalize(scores)
    print("\n4. Min-Max Normalization [0, 1]")
    print(f"   Original scores   : {scores}")
    print(f"   Normalized scores : {normalized_scores}")
    print("=" * 60)


if __name__ == "__main__":
    main()
