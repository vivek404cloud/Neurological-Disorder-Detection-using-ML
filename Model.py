import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent / ".matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn import svm
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def main():
    project_dir = Path(__file__).resolve().parent
    dataset_path = project_dir / "parkinsoncleaned.csv"
    output_path = project_dir / "parkinson_analysis.png"

    # 1. Load dataset
    parkinsons_data = pd.read_csv(dataset_path)

    X = parkinsons_data.drop(columns=["name", "status"])
    Y = parkinsons_data["status"]

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=2, stratify=Y
    )

    # 2. Standardize and train
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train_std = scaler.transform(X_train)
    X_test_std = scaler.transform(X_test)

    model = svm.SVC(kernel="linear")
    model.fit(X_train_std, Y_train)

    train_acc = accuracy_score(Y_train, model.predict(X_train_std))
    test_acc = accuracy_score(Y_test, model.predict(X_test_std))

    # 3. Combined visualization
    fig, axes = plt.subplots(3, 2, figsize=(16, 18))
    fig.suptitle(
        "Parkinson's Data Analysis & Model Performance",
        fontsize=20,
        fontweight="bold",
    )

    sns.countplot(ax=axes[0, 0], x="status", data=parkinsons_data)
    axes[0, 0].set_title("Status Distribution (0: Healthy, 1: Parkinson)")
    axes[0, 0].set_xticks([0, 1])
    axes[0, 0].set_xticklabels(["Healthy", "Parkinson"])

    axes[0, 1].bar(
        ["Train Accuracy", "Test Accuracy"],
        [train_acc, test_acc],
        color=["skyblue", "salmon"],
    )
    axes[0, 1].set_title("Model Accuracy")
    axes[0, 1].set_ylim(0.8, 1.0)

    corr = parkinsons_data.drop(columns=["name"]).corr()
    sns.heatmap(corr, ax=axes[1, 0], cmap="coolwarm", annot=False)
    axes[1, 0].set_title("Feature Correlation Heatmap")

    features = ["MDVP:Fo(Hz)", "MDVP:Jitter(%)", "MDVP:Shimmer"]
    plot_coords = [(1, 1), (2, 0), (2, 1)]

    for i, feature in enumerate(features):
        row, col = plot_coords[i]
        sns.histplot(
            ax=axes[row, col],
            data=parkinsons_data,
            x=feature,
            hue="status",
            kde=True,
        )
        axes[row, col].set_title(f"{feature} Distribution")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Training Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Saved analysis chart to: {output_path}")


if __name__ == "__main__":
    main()
