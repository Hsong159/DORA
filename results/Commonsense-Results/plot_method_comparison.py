from pathlib import Path
import argparse
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


TASKS = [
    "BoolQ",
    "PIQA",
    "SIQA",
    "HellaSwag",
    "WinoGrande",
    "ARC-e",
    "ARC-c",
    "OBQA",
    "Avg.",
]


def plot_method_comparison(csv_path: Path, output_path: Optional[Path] = None) -> Path:
    csv_path = csv_path.expanduser().resolve()
    if output_path is None:
        output_path = csv_path.with_name(f"{csv_path.stem}_chart.png")
    else:
        output_path = output_path.expanduser().resolve()

    df = pd.read_csv(csv_path)
    df_melted = df.melt(
        id_vars=["Method"],
        value_vars=TASKS,
        var_name="Task",
        value_name="Accuracy",
    )

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(16, 6))

    ax = sns.barplot(
        data=df_melted,
        x="Task",
        y="Accuracy",
        hue="Method",
        palette="Set2",
    )

    plt.title(
        "Performance Comparison of Fine-Tuning Methods Under Strict Compute Constraints",
        fontsize=18,
        pad=15,
    )
    plt.ylabel("Accuracy (%)", fontsize=14)
    plt.xlabel("Datasets", fontsize=14)
    plt.ylim(30, 100)
    plt.legend(title="Method", bbox_to_anchor=(1.01, 1), loc="upper left")

    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(
                format(height, ".1f"),
                (p.get_x() + p.get_width() / 2.0, height),
                ha="center",
                va="center",
                xytext=(0, 9),
                textcoords="offset points",
                fontsize=9,
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.show()
    plt.close()

    print(f"Chart successfully saved to: {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a grouped method-comparison bar chart from a CSV file."
    )
    parser.add_argument("csv_path", type=Path, help="Path to the input CSV file.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output PNG path. Defaults to <csv_name>_chart.png.",
    )
    args = parser.parse_args()

    plot_method_comparison(args.csv_path, args.output)


if __name__ == "__main__":
    main()
