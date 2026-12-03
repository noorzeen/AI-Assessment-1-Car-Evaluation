
import csv
from pathlib import Path
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# AI Assessment 1 - Car Evaluation Dataset
# Algorithm 1: Explainable Rule-Based Classification
# AI assistance used for evaluation and code restructuring.

# Dataset location
data_file = Path(__file__).parent / "data" / "car.data"


# Rule-based AI classifier
def classify_car(car):

    # Rule 1: Low safety
    if car["safety"] == "low":
        return "unacc", "Low safety level"

    # Rule 2: Only two passenger places
    if car["persons"] == "2":
        return "unacc", "Only two passenger places"

    # Rule 3: High safety and low costs
    if (
        car["safety"] == "high"
        and car["buying"] == "low"
        and car["maint"] == "low"
        and car["persons"] in ["4", "more"]
    ):
        return "vgood", "High safety and low costs"

    # Fallback rule
    return "unacc", "Default classification: unacceptable"


# Dataset column names
columns = [
    "buying",
    "maint",
    "doors",
    "persons",
    "lug_boot",
    "safety",
    "class"
]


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

            # Get prediction and explanation
            prediction, explanation = classify_car(car)

            # Actual classification from dataset
            actual = car["class"]

            actual_classes.append(actual)
            predicted_classes.append(prediction)

            total += 1

            # Count classified cars
            if prediction != "unknown":
                covered += 1

            # Count correct predictions
            if prediction == actual:
                correct += 1

    # Calculate accuracy and coverage
    accuracy = (correct / total) * 100
    coverage = (covered / total) * 100

    # Display results
    print("\n===== AI ASSESSMENT 1 =====")
    print("Algorithm 1: Rule-Based Car Classification")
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

    plt.title("Algorithm 1 - Confusion Matrix")
    plt.tight_layout()

    # Save figure for the research paper
    figure_path = (
        Path(__file__).parent
        / "algorithm_1_confusion_matrix.png"
    )

    plt.savefig(figure_path, dpi=300)

    print("\nFigure saved to:", figure_path)

    plt.show()
