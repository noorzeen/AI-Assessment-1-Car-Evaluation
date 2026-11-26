"""Explore the original UCI Car Evaluation Dataset using built-in Python."""
import csv
from collections import Counter
from pathlib import Path

DATA_FILE = Path(__file__).resolve().parent / "data" / "car.data"
COLUMNS = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]

if not DATA_FILE.exists():
    print("The original car.data file is not downloaded yet.")
    print("Run: py download_data.py")
    print("Then run: py explore_data.py")
    raise SystemExit(1)

with DATA_FILE.open("r", encoding="utf-8", newline="") as handle:
    rows = list(csv.reader(handle))

if any(len(row) != len(COLUMNS) for row in rows):
    raise ValueError("Some dataset rows do not have seven columns.")

print("Total car records:", len(rows))
print("Number of columns:", len(COLUMNS))
print("\nFirst five records:")
for row in rows[:5]:
    print(dict(zip(COLUMNS, row)))

print("\nClassification counts:")
counts = Counter(row[-1] for row in rows)
for label in ("unacc", "acc", "good", "vgood"):
    print(f"{label}: {counts[label]}")
