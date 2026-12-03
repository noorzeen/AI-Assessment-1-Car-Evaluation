
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from algorithm_1 import classify_car as classify_1
from algorithm_2 import classify_car as classify_2

# AI Assessment 1 - Comparative Evaluation
# AI assistance used for comparison and code restructuring.

# Dataset location
data_file = Path(__file__).parent / "data" / "car.data"

columns = [
    "buying", "maint", "doors", "persons",
    "lug_boot", "safety", "class"
]

labels = ["unacc", "acc", "good", "vgood"]

# Store actual and predicted classifications
actual_classes = []
predictions_1 = []
predictions_2 = []

# Run both algorithms on the same dataset
with data_file.open("r", encoding="utf-8") as file:

    reader = csv.DictReader(file, fieldnames=columns)

    for car in reader:

        prediction_1, explanation_1 = classify_1(car)
        prediction_2, explanation_2 = classify_2(car)

        actual_classes.append(car["class"])
        predictions_1.append(prediction_1)
        predictions_2.append(prediction_2)

# Generate confusion matrices automatically
matrix_1 = confusion_matrix(
    actual_classes,
    predictions_1,
    labels=labels
)

matrix_2 = confusion_matrix(
    actual_classes,
    predictions_2,
    labels=labels
)

# Calculate evaluation metrics directly from predictions
def calculate_metrics(actual, predicted):

    return [
        accuracy_score(actual, predicted) * 100,

        precision_score(
            actual, predicted,
            labels=labels,
            average="macro",
            zero_division=0
        ) * 100,

        recall_score(
            actual, predicted,
            labels=labels,
            average="macro",
            zero_division=0
        ) * 100,

        f1_score(
            actual, predicted,
            labels=labels,
            average="macro",
            zero_division=0
        ) * 100
    ]


# Calculate results for both algorithms
algorithm_1 = calculate_metrics(
    actual_classes, predictions_1
)

algorithm_2 = calculate_metrics(
    actual_classes, predictions_2
)

metrics = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1-score"
]

# Calculate classification coverage
coverage_1 = (
    sum(p != "unknown" for p in predictions_1)
    / len(actual_classes) * 100
)

coverage_2 = (
    sum(p != "unknown" for p in predictions_2)
    / len(actual_classes) * 100
)

# Display comparison in the terminal
print("\n===== ALGORITHM COMPARISON =====")

print("Total records:", len(actual_classes))

print("\nAlgorithm 1 Confusion Matrix:")
print(matrix_1)

print("\nAlgorithm 2 Confusion Matrix:")
print(matrix_2)

print("\nPerformance Metrics:")

for i, metric in enumerate(metrics):
    print(
        f"{metric}: "
        f"Algorithm 1 = {algorithm_1[i]:.2f}% | "
        f"Algorithm 2 = {algorithm_2[i]:.2f}%"
    )

print(
    f"Coverage: Algorithm 1 = {coverage_1:.2f}% | "
    f"Algorithm 2 = {coverage_2:.2f}%"
)

# Create comparison chart
x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

bars_1 = ax.bar(
    x - width / 2,
    algorithm_1,
    width,
    label="Algorithm 1",
    color="steelblue"
)

bars_2 = ax.bar(
    x + width / 2,
    algorithm_2,
    width,
    label="Algorithm 2",
    color="seagreen"
)

ax.set_ylabel("Performance (%)")
ax.set_title("Performance Comparison of Rule-Based Algorithms")

ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 100)

ax.legend()
ax.grid(axis="y", alpha=0.2)

# Display percentages above each bar
ax.bar_label(bars_1, fmt="%.2f%%", padding=3)
ax.bar_label(bars_2, fmt="%.2f%%", padding=3)

plt.tight_layout()

# Save the figure for the research paper
figure_path = (
    Path(__file__).parent
    / "algorithm_comparison.png"
)

plt.savefig(figure_path, dpi=300)

print("\nFigure saved to:", figure_path)

plt.show()
