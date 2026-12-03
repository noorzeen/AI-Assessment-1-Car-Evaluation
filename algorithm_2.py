
import csv
from pathlib import Path
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# AI Assessment 1
# Algorithm 2: Priority-Based Car Classification
# AI assistance used for evaluation and code restructuring.

data_file = Path(__file__).parent / "data" / "car.data"

columns = [
    "buying", "maint", "doors", "persons",
    "lug_boot", "safety", "class"
]


def classify_car(car):

    # Priority 1: Reject unsafe or very small cars
    if car["safety"] == "low":
        return "unacc", "Low safety"

    if car["persons"] == "2":
        return "unacc", "Insufficient passenger capacity"

    # Priority 2: Consider buying and maintenance costs
    if car["buying"] == "vhigh" and car["maint"] == "vhigh":
        return "unacc", "Very high costs"

    # Priority 3: Reward safe and affordable cars
    if (
        car["safety"] == "high"
        and car["persons"] in ["4", "more"]
        and car["buying"] in ["low", "med"]
        and car["maint"] in ["low", "med"]
    ):
        return "vgood", "High safety and affordable costs"

    # Priority 4: Accept other reasonably safe cars
    if car["safety"] in ["med", "high"]:
        return "acc", "Acceptable safety level"

    return "unacc", "Default classification"


# Run evaluation only when executed directly
if __name__ == "__main__":

    # Evaluation counters
    correct = 0
    total = 0
    covered = 0

    # Store actual and predicted classifications
    actual_classes = []
    predicted_classes = []

    # Read the dataset
    with data_file.open("r", encoding="utf-8") as file:

        reader = csv.DictReader(file, fieldnames=columns)

        for car in reader:

            prediction, explanation = classify_car(car)
            actual = car["class"]

            actual_classes.append(actual)
            predicted_classes.append(prediction)

            total += 1

            if prediction != "unknown":
                covered += 1

            if prediction == actual:
                correct += 1

    # Calculate accuracy and coverage
    accuracy = correct / total * 100
    coverage = covered / total * 100

    # Display results
    print("\n===== AI ASSESSMENT 1 =====")
    print("Algorithm 2: Priority-Based Rules")
    print("===========================")

    print("Total cars:", total)
    print("Correct predictions:", correct)
    print("Accuracy:", round(accuracy, 2), "%")
    print("Rule coverage:", round(coverage, 2), "%")

    print("===========================")

    # Classification report
    labels = ["unacc", "acc", "good", "vgood"]

    print("\nClassification Report:")

    print(classification_report(
        actual_classes,
        predicted_classes,
        labels=labels,
        digits=4,
        zero_division=0
    ))

    # Calculate confusion matrix
    matrix = confusion_matrix(
        actual_classes,
        predicted_classes,
        labels=labels
    )

    print("\nConfusion Matrix:")
    print(matrix)

    # Create confusion matrix figure
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels
    )

    display.plot(cmap="Blues")

    plt.title("Algorithm 2 - Confusion Matrix")
    plt.tight_layout()

    # Save figure for the research paper
    figure_path = (
        Path(__file__).parent
        / "algorithm_2_confusion_matrix.png"
    )

    plt.savefig(figure_path, dpi=300)

    print("\nFigure saved to:", figure_path)

    plt.show()
