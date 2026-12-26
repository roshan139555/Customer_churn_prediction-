"""Exploratory data analysis: saves 12 charts to visualizations/."""
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from data_preprocessing import CLEAN_PATH, REPORTS, VIZ

sns.set_theme(style="whitegrid")
LABELS = {"No": "#4C72B0", "Yes": "#C44E52"}


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(VIZ / f"{name}.png", dpi=150)
    plt.close(fig)


def _rate(df, col):
    return df.groupby(col)["Churn"].apply(lambda s: 100 * s.eq("Yes").mean())


def _rate_chart(df, col, title, xlabel, name):
    rate = _rate(df, col).sort_values(ascending=False)
    counts = df[col].value_counts()
    labels = [f"{str(i).replace(' (automatic)', chr(10) + '(automatic)')}\nn={counts[i]:,}"
              for i in rate.index]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, rate.values, color="#C44E52")
    ax.bar_label(bars, fmt="%.1f%%")
    ax.set(title=title, xlabel=xlabel, ylabel="Churn rate (%)", ylim=(0, rate.max() * 1.15))
    _save(fig, name)
    return ", ".join(f"{i}: {v:.1f}%" for i, v in rate.items())


def _hist(df, col, title, xlabel, name):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df, x=col, hue="Churn", palette=LABELS, bins=36, multiple="stack", ax=ax)
    ax.set(title=title, xlabel=xlabel, ylabel="Customers")
    _save(fig, name)
    med = df.groupby("Churn")[col].median()
    return f"Median for churners {med['Yes']:.1f} vs retained {med['No']:.1f}."


def run():
    VIZ.mkdir(exist_ok=True)
    df = pd.read_csv(CLEAN_PATH)
    notes = {}

    counts = df["Churn"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(counts.index, counts.values, color=[LABELS[i] for i in counts.index])
    ax.bar_label(bars, labels=[f"{v:,} ({v / len(df):.1%})" for v in counts.values])
    ax.set(title="Churn distribution", xlabel="Churn", ylabel="Customers")
    _save(fig, "01_churn_distribution")
    notes["01_churn_distribution"] = f"{counts['Yes'] / len(df):.1%} churned: the classes are imbalanced."

    seg = df.assign(Senior=df["SeniorCitizen"].map({0: "Not senior", 1: "Senior"}))
    for name, col, title, xlabel in [
        ("02_churn_by_gender", "gender", "Churn rate by gender", "Gender"),
        ("03_churn_by_senior", "Senior", "Churn rate by senior citizen status", "Customer group"),
        ("04_churn_by_contract", "Contract", "Customers who churned, by contract type", "Contract"),
        ("05_churn_by_payment", "PaymentMethod", "Churn rate by payment method", "Payment method"),
        ("06_churn_by_internet", "InternetService", "Churn rate by internet service", "Internet service"),
    ]:
        if name == "04_churn_by_contract":
            table = pd.crosstab(df[col], df["Churn"])
            fig, ax = plt.subplots(figsize=(8, 5))
            table.plot.bar(ax=ax, color=LABELS, rot=0)
            ax.set(title="Contract-wise churn (customer counts)", xlabel=xlabel, ylabel="Customers")
            _save(fig, name)
            notes[name] = "Churned customers by contract: " + ", ".join(
                f"{i}: {v:,}" for i, v in table["Yes"].items())
        else:
            notes[name] = _rate_chart(seg, col, title, xlabel, name)

    notes["07_tenure_distribution"] = _hist(df, "tenure", "Tenure distribution", "Tenure (months)", "07_tenure_distribution")
    notes["08_monthly_charges"] = _hist(df, "MonthlyCharges", "Monthly charges distribution", "Monthly charges ($)", "08_monthly_charges")
    notes["09_total_charges"] = _hist(df, "TotalCharges", "Total charges distribution", "Total charges ($)", "09_total_charges")

    num = df[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]].assign(
        Churn=df["Churn"].eq("Yes").astype(int))
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set(title="Correlation heatmap", xlabel="Feature", ylabel="Feature")
    _save(fig, "10_correlation_heatmap")
    notes["10_correlation_heatmap"] = (
        f"Correlation with churn: tenure {corr.loc['tenure', 'Churn']:.2f}, "
        f"MonthlyCharges {corr.loc['MonthlyCharges', 'Churn']:.2f}, "
        f"TotalCharges {corr.loc['TotalCharges', 'Churn']:.2f}. "
        f"Tenure and TotalCharges are strongly related ({corr.loc['tenure', 'TotalCharges']:.2f}).")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(df, x="tenure", y="MonthlyCharges", hue="Churn", palette=LABELS, s=10, alpha=0.5, ax=ax)
    ax.set(title="Monthly charges vs tenure", xlabel="Tenure (months)", ylabel="Monthly charges ($)")
    _save(fig, "11_monthly_vs_tenure")
    new_high = df[(df.tenure <= 12) & (df.MonthlyCharges > 70)]
    notes["11_monthly_vs_tenure"] = (
        f"Customers with tenure <= 12 months and charges > $70 churn at "
        f"{new_high.Churn.eq('Yes').mean():.1%} (n={len(new_high):,}).")

    notes["12_churn_pct_by_contract"] = _rate_chart(
        df, "Contract", "Churn percentage by contract type", "Contract", "12_churn_pct_by_contract")

    text = "# EDA findings\n\n" + "\n".join(f"- **{k}**: {v}" for k, v in notes.items())
    text += ("\n\nThese are associations in observational data, not proof of cause. "
             "Contract, tenure, internet service and payment method are also related to one another.\n")
    (REPORTS / "eda_findings.md").write_text(text)
    return notes


if __name__ == "__main__":
    matplotlib.use("Agg")
    for key, value in run().items():
        print(f"{key}: {value}")
