
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# AI Assessment 1 - Comparative Evaluation
# AI assistance used to develop the comparison graph.

# Confusion matrices from the two experiments
matrix_1 = np.array([
    [1209, 0, 0, 1],
    [384, 0, 0, 0],
    [59, 0, 0, 10],
    [52, 0, 0, 13]
])

matrix_2 = np.array([
    [1008, 198, 0, 4],
    [0, 374, 0, 10],
    [0, 39, 0, 30],
    [0, 13, 0, 52]
])


# Calculate evaluation metrics
def calculate_metrics(matrix):

    correct = np.diag(matrix)

    accuracy = correct.sum() / matrix.sum()

    precision = np.divide(
        correct,
        matrix.sum(axis=0),
        out=np.zeros(4),
        where=matrix.sum(axis=0) != 0
    )

    recall = correct / matrix.sum(axis=1)

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(4),
        where=(precision + recall) != 0
    )

    return [
        accuracy * 100,
        precision.mean() * 100,
        recall.mean() * 100,
        f1.mean() * 100
    ]


# Calculate results for both algorithms
algorithm_1 = calculate_metrics(matrix_1)
algorithm_2 = calculate_metrics(matrix_2)

metrics = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1-score"
]

# Display comparison in the terminal
print("\n===== ALGORITHM COMPARISON =====")

for i, metric in enumerate(metrics):
    print(
        f"{metric}: "
        f"Algorithm 1 = {algorithm_1[i]:.2f}% | "
        f"Algorithm 2 = {algorithm_2[i]:.2f}%"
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
