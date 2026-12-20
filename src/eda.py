
import pandas as pd
import plotly.express as px
from pathlib import Path

from data_inspection import load_dataset


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURE_PATH = PROJECT_ROOT / "reports" / "figures"

FIGURE_PATH.mkdir(parents=True, exist_ok=True)


def save_chart(fig, filename):
    """Save interactive chart as an HTML file."""

    output_file = FIGURE_PATH / filename
    fig.write_html(str(output_file))

    print(f"Chart saved: {output_file}")


def analyze_dataset(df, subject):
    """Perform exploratory data analysis."""

    print("\n" + "=" * 55)
    print(f"EDA REPORT: {subject}")
    print("=" * 55)

    # 1. Academic performance summary
    print("\nAcademic Performance Summary:")

    print(
        df[["G1", "G2", "G3"]].describe()
    )

    # 2. Final grade distribution
    grade_fig = px.histogram(
        df,
        x="G3",
        nbins=21,
        title=f"{subject}: Final Grade Distribution",
        labels={"G3": "Final Grade", "count": "Students"},
        color_discrete_sequence=["#2878B5"]
    )

    grade_fig.update_layout(
        template="plotly_white",
        xaxis_title="Final Grade (0-20)",
        yaxis_title="Number of Students",
        bargap=0.1
    )

    save_chart(
        grade_fig,
        f"{subject.lower()}_grade_distribution.html"
    )

    # 3. Study time versus final grade
    study_fig = px.box(
        df,
        x="studytime",
        y="G3",
        title=f"{subject}: Study Time vs Final Grade",
        labels={
            "studytime": "Weekly Study Time Category",
            "G3": "Final Grade"
        },
        color="studytime",
        color_discrete_sequence=px.colors.qualitative.Set2
    )

    study_fig.update_layout(
        template="plotly_white",
        showlegend=False
    )

    save_chart(
        study_fig,
        f"{subject.lower()}_studytime_analysis.html"
    )

    # 4. Absences versus final grade
    absence_fig = px.scatter(
        df,
        x="absences",
        y="G3",
        title=f"{subject}: Absences vs Final Grade",
        labels={
            "absences": "Number of Absences",
            "G3": "Final Grade"
        },
        opacity=0.65,
        color_discrete_sequence=["#E07A5F"]
    )

    absence_fig.update_layout(
        template="plotly_white"
    )

    save_chart(
        absence_fig,
        f"{subject.lower()}_absence_analysis.html"
    )

    # 5. Numerical feature correlation
    numerical_df = df.select_dtypes(
        include="number"
    )

    correlation = numerical_df.corr()

    heatmap_fig = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=f"{subject}: Numerical Feature Correlation"
    )

    heatmap_fig.update_layout(
        template="plotly_white",
        width=950,
        height=800
    )

    save_chart(
        heatmap_fig,
        f"{subject.lower()}_correlation_heatmap.html"
    )

    # 6. Print useful observations
    print("\nFinal Grade Statistics:")

    print("Mean:", round(df["G3"].mean(), 2))
    print("Median:", round(df["G3"].median(), 2))
    print("Minimum:", df["G3"].min())
    print("Maximum:", df["G3"].max())

    print(
        "\nCorrelation with final grade:"
    )

    print(
        correlation["G3"]
        .sort_values(ascending=False)
    )


if __name__ == "__main__":

    # Load datasets
    portuguese_df = load_dataset("student-por.csv")
    mathematics_df = load_dataset("student-mat.csv")

    # Analyze Portuguese dataset
    analyze_dataset(
        portuguese_df,
        "Portuguese"
    )

    # Analyze Mathematics dataset
    analyze_dataset(
        mathematics_df,
        "Mathematics"
    )

    # 7. Compare both subjects
    comparison_df = pd.concat(
        [
            portuguese_df[["G3"]].assign(
                Subject="Portuguese"
            ),
            mathematics_df[["G3"]].assign(
                Subject="Mathematics"
            )
        ],
        ignore_index=True
    )

    comparison_fig = px.box(
        comparison_df,
        x="Subject",
        y="G3",
        color="Subject",
        title="Final Grade Comparison: Mathematics vs Portuguese",
        labels={
            "G3": "Final Grade",
            "Subject": "Subject"
        }
    )

    comparison_fig.update_layout(
        template="plotly_white",
        showlegend=False
    )

    save_chart(
        comparison_fig,
        "subject_grade_comparison.html"
    )

    print("\nEDA completed successfully!")
