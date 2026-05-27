from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLOTS_DIR = PROJECT_ROOT / "Results" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

results = pd.DataFrame({
    "Model": ["Speech-only CNN", "Text-only DistilBERT", "Multimodal Fusion"],
    "Accuracy": [100.0, 15.83, 100.0]
})

results.to_csv(PROJECT_ROOT / "Results" / "accuracy_results.csv", index=False)

plt.figure(figsize=(8, 5))
plt.bar(results["Model"], results["Accuracy"])
plt.ylabel("Validation Accuracy (%)")
plt.title("Model Accuracy Comparison")
plt.ylim(0, 110)
plt.xticks(rotation=20, ha="right")

for i, acc in enumerate(results["Accuracy"]):
    plt.text(i, acc + 2, f"{acc:.2f}%", ha="center")

plt.tight_layout()
plt.savefig(PLOTS_DIR / "accuracy_comparison.png", dpi=300)
plt.close()

print("Saved:")
print(PROJECT_ROOT / "Results" / "accuracy_results.csv")
print(PLOTS_DIR / "accuracy_comparison.png")