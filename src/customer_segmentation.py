"""K-Means customer segmentation. Churn and customerID are never clustering inputs."""
import joblib
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data_preprocessing import (CLEAN_PATH, MODELS, NUMERIC, PROCESSED, RANDOM_STATE,
                                REPORTS, SERVICES, VIZ, add_service_count)

CAT = ["Contract", "InternetService"]
NUM = NUMERIC + ["ServiceCount"]
INPUTS = NUMERIC + CAT + SERVICES
# Silhouette is highest at small k; see README for why this value was chosen.
FINAL_K = 4


def build_cluster_preprocessor():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return Pipeline([
        ("services", FunctionTransformer(add_service_count)),
        ("columns", ColumnTransformer([("num", numeric, NUM), ("cat", categorical, CAT)])),
    ])


def kmeans(k):
    return KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)


def search_k(Z, ks=range(2, 9)):
    rows = []
    for k in ks:
        model = kmeans(k).fit(Z)
        rows.append({"k": k, "inertia": model.inertia_,
                     "silhouette": silhouette_score(Z, model.labels_)})
    return pd.DataFrame(rows).set_index("k")


def name_segments(profile):
    """Name clusters from their measured tenure and charges, not from cluster ids."""
    names = {}
    for cluster, row in profile.iterrows():
        age = "New / Early-Life" if row.avg_tenure < 24 else "Established"
        if row.avg_monthly >= 70:
            spend = "High-Spend"
        elif row.avg_monthly <= 40:
            spend = "Low-Spend"
        else:
            spend = "Mid-Spend"
        names[cluster] = f"{age} {spend}"
    if len(set(names.values())) < len(names):
        names = {c: f"{n} (cluster {c})" for c, n in names.items()}
    return names


def run(k=FINAL_K):
    VIZ.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = pd.read_csv(CLEAN_PATH)
    pre = build_cluster_preprocessor()
    Z = pre.fit_transform(df[INPUTS])
    scores = search_k(Z)
    model = kmeans(k).fit(Z)
    df["Cluster"] = model.labels_
    data = add_service_count(df)

    grouped = data.groupby("Cluster")
    profile = pd.DataFrame({
        "customers": grouped.size(),
        "avg_tenure": grouped.tenure.mean(),
        "avg_monthly": grouped.MonthlyCharges.mean(),
        "avg_total": grouped.TotalCharges.mean(),
        "avg_services": grouped.ServiceCount.mean(),
        "churn_pct": grouped.Churn.apply(lambda s: 100 * s.eq("Yes").mean()),
    })
    names = name_segments(profile)
    profile.insert(0, "segment", pd.Series(names))
    contract = 100 * pd.crosstab(data.Cluster, data.Contract, normalize="index")
    internet = 100 * pd.crosstab(data.Cluster, data.InternetService, normalize="index")
    services = 100 * grouped[SERVICES].agg(lambda s: s.eq("Yes").mean())
    df["Segment"] = df["Cluster"].map(names)

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
    a.plot(scores.index, scores.inertia, "o-")
    a.axvline(k, ls="--", color="grey")
    a.set(title="Elbow method", xlabel="Number of clusters (k)", ylabel="Inertia")
    b.plot(scores.index, scores.silhouette, "o-")
    b.axvline(k, ls="--", color="grey")
    b.set(title="Silhouette score", xlabel="Number of clusters (k)", ylabel="Score")
    fig.tight_layout()
    fig.savefig(VIZ / "18_elbow_silhouette.png", dpi=150)

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=df, x="tenure", y="MonthlyCharges", hue="Segment", s=10, alpha=0.6, ax=ax)
    ax.set(title="Customer segments", xlabel="Tenure (months)", ylabel="Monthly charges ($)")
    fig.tight_layout()
    fig.savefig(VIZ / "19_segments_tenure_charges.png", dpi=150)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    xy = pca.fit_transform(Z)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(x=xy[:, 0], y=xy[:, 1], hue=df.Segment, s=10, alpha=0.6, ax=ax)
    ev = pca.explained_variance_ratio_
    ax.set(title="Customer segments (PCA projection)",
           xlabel=f"PC1 ({ev[0]:.0%} variance)", ylabel=f"PC2 ({ev[1]:.0%} variance)")
    fig.tight_layout()
    fig.savefig(VIZ / "20_segments_pca.png", dpi=150)

    for table, title, ylabel, fname in [
        (contract, "Contract distribution by segment", "Share of customers (%)", "21_segment_contracts"),
        (services, "Add-on service usage by segment", "Customers using service (%)", "22_segment_services"),
        (profile[["churn_pct"]], "Churn rate by segment", "Churn rate (%)", "23_segment_churn"),
    ]:
        ax = table.rename(index=names).plot.bar(figsize=(10, 5), rot=0, legend=table.shape[1] > 1)
        ax.set(title=title, xlabel="Segment", ylabel=ylabel)
        ax.figure.tight_layout()
        ax.figure.savefig(VIZ / f"{fname}.png", dpi=150)
    plt.close("all")

    joblib.dump(pre, MODELS / "cluster_preprocessor.joblib")
    joblib.dump({"model": model, "segment_names": names}, MODELS / "kmeans_model.joblib")
    df.to_csv(PROCESSED / "telco_segmented.csv", index=False)
    scores.round(4).to_csv(REPORTS / "cluster_k_scores.csv")
    profile.round(2).to_csv(REPORTS / "cluster_profile.csv")
    pd.concat({"contract": contract, "internet": internet, "services": services},
              axis=1).round(1).to_csv(REPORTS / "cluster_distributions.csv")
    return scores, profile, contract, internet, services


def main():
    for table in run():
        print(table.round(3).to_string(), "\n")


if __name__ == "__main__":
    matplotlib.use("Agg")
    main()
