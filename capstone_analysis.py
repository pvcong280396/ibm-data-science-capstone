"""SpaceX Falcon 9 landing prediction: scraping, EDA charts, SQL queries and classification models.

Usage: python capstone_analysis.py <data_dir> <output_dir>
"""
import json
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from bs4 import BeautifulSoup
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.15)
COLORS = {0: "#D55E00", 1: "#0072B2"}
LABELS = {0: "Not landed (0)", 1: "Landed (1)"}
results = {}


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=150)
    plt.close()


# 1. Web scraping: parse the Falcon 9 launch tables of the Wikipedia snapshot
soup = BeautifulSoup((DATA / "wiki.html").read_text(encoding="utf8"), "html.parser")
scraped = 0
for table in soup.find_all("table", "wikitable plainrowheaders collapsible"):
    for row in table.find_all("tr"):
        if row.th and row.th.string and row.th.string.strip().isdigit():
            scraped += 1
results["wiki_title"] = soup.title.string
results["wiki_launch_rows"] = scraped

# 2. Exploratory data analysis with visualization
df = pd.read_csv(DATA / "part2.csv")
df["Year"] = pd.to_datetime(df["Date"]).dt.year
results["success_rate"] = df["Class"].mean()


def scatter(x, y, name, title, xlabel, ylabel):
    plt.figure(figsize=(12, 5.6))
    order = sorted(df[y].unique())
    data = df.assign(**{y: pd.Categorical(df[y], order), "Landing": df["Class"].map(LABELS)})
    ax = sns.stripplot(data=data, x=x, y=y, hue="Landing", hue_order=[LABELS[0], LABELS[1]],
                       palette=[COLORS[0], COLORS[1]], jitter=0.18, size=8, alpha=0.8)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.legend(title="First stage", loc="upper left", bbox_to_anchor=(1, 1))
    save(name)


scatter("FlightNumber", "LaunchSite", "flight_site", "Flight Number vs. Launch Site", "Flight Number", "Launch Site")
scatter("PayloadMass", "LaunchSite", "payload_site", "Payload Mass vs. Launch Site", "Payload Mass (kg)", "Launch Site")
scatter("FlightNumber", "Orbit", "flight_orbit", "Flight Number vs. Orbit Type", "Flight Number", "Orbit")
scatter("PayloadMass", "Orbit", "payload_orbit", "Payload Mass vs. Orbit Type", "Payload Mass (kg)", "Orbit")

orbit = df.groupby("Orbit")["Class"].agg(["mean", "count"]).sort_values("mean", ascending=False)
plt.figure(figsize=(12, 5.6))
ax = sns.barplot(x=orbit.index, y=orbit["mean"] * 100, color=COLORS[1])
for i, (rate, n) in enumerate(orbit.itertuples(index=False)):
    ax.text(i, rate * 100 + 1.5, f"{rate:.0%}\nn={int(n)}", ha="center", fontsize=11)
ax.set(title="Landing Success Rate by Orbit Type", xlabel="Orbit", ylabel="Success rate (%)", ylim=(0, 118))
save("orbit_rate")
results["orbit"] = orbit.round(4).to_dict("index")

yearly = df.groupby("Year")["Class"].agg(["mean", "count"])
plt.figure(figsize=(12, 5.6))
ax = sns.lineplot(x=yearly.index, y=yearly["mean"] * 100, marker="o", markersize=9, color=COLORS[1])
for year, rate in yearly["mean"].items():
    ax.text(year, rate * 100 + 4, f"{rate:.0%}", ha="center", fontsize=11)
ax.set(title="Yearly Landing Success Rate", xlabel="Year", ylabel="Success rate (%)", ylim=(-5, 108))
ax.set_xticks(yearly.index)
save("yearly")
results["yearly"] = yearly.round(4).to_dict("index")
results["site"] = df.groupby("LaunchSite")["Class"].agg(["mean", "count"]).round(4).to_dict("index")
results["heavy"] = df[df["PayloadMass"] > 10000].groupby("LaunchSite")["Class"].agg(["mean", "count"]).round(4).to_dict("index")
results["vafb_max_payload"] = df.loc[df["LaunchSite"] == "VAFB SLC 4E", "PayloadMass"].max()
results["flights_by_half"] = {"1-45": df[df["FlightNumber"] <= 45]["Class"].mean(), "46-90": df[df["FlightNumber"] > 45]["Class"].mean()}

# 3. Exploratory data analysis with SQL
con = sqlite3.connect(":memory:")
pd.read_csv(DATA / "sql.csv").to_sql("SPACEXTABLE", con, index=False)
QUERIES = {
    "sites": 'SELECT DISTINCT "Launch_Site" FROM SPACEXTABLE',
    "cca": 'SELECT "Date", "Booster_Version", "Launch_Site", "PAYLOAD_MASS__KG_", "Orbit", "Landing_Outcome"\nFROM SPACEXTABLE WHERE "Launch_Site" LIKE \'CCA%\' LIMIT 5',
    "nasa_mass": 'SELECT SUM("PAYLOAD_MASS__KG_") AS Total_Payload_Mass\nFROM SPACEXTABLE WHERE "Customer" = \'NASA (CRS)\'',
    "avg_v11": 'SELECT AVG("PAYLOAD_MASS__KG_") AS Avg_Payload_Mass\nFROM SPACEXTABLE WHERE "Booster_Version" = \'F9 v1.1\'',
    "first_ground": 'SELECT MIN("Date") AS First_Ground_Pad_Success\nFROM SPACEXTABLE WHERE "Landing_Outcome" = \'Success (ground pad)\'',
    "drone_4_6": 'SELECT "Booster_Version", "PAYLOAD_MASS__KG_" FROM SPACEXTABLE\nWHERE "Landing_Outcome" = \'Success (drone ship)\'\n  AND "PAYLOAD_MASS__KG_" > 4000 AND "PAYLOAD_MASS__KG_" < 6000',
    "missions": 'SELECT TRIM("Mission_Outcome") AS Mission_Outcome, COUNT(*) AS Total\nFROM SPACEXTABLE GROUP BY TRIM("Mission_Outcome")',
    "max_payload": 'SELECT "Booster_Version", "PAYLOAD_MASS__KG_" FROM SPACEXTABLE\nWHERE "PAYLOAD_MASS__KG_" = (SELECT MAX("PAYLOAD_MASS__KG_") FROM SPACEXTABLE)',
    "fail_2015": 'SELECT substr("Date", 6, 2) AS Month, "Landing_Outcome", "Booster_Version", "Launch_Site"\nFROM SPACEXTABLE WHERE "Landing_Outcome" = \'Failure (drone ship)\'\n  AND substr("Date", 1, 4) = \'2015\'',
    "rank": 'SELECT "Landing_Outcome", COUNT(*) AS Total FROM SPACEXTABLE\nWHERE "Date" BETWEEN \'2010-06-04\' AND \'2017-03-20\'\nGROUP BY "Landing_Outcome" ORDER BY Total DESC',
}
results["sql"] = {}
for key, query in QUERIES.items():
    table = pd.read_sql(query, con)
    results["sql"][key] = {"query": query, "columns": list(table.columns), "rows": table.values.tolist()}

# 4. Predictive analysis (classification)
X = StandardScaler().fit_transform(pd.read_csv(DATA / "part3.csv"))
Y = df["Class"].to_numpy()
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)
MODELS = {
    "Logistic Regression": (LogisticRegression(), {"C": [0.01, 0.1, 1], "penalty": ["l2"], "solver": ["lbfgs"]}),
    "SVM": (SVC(), {"kernel": ["linear", "rbf", "poly", "sigmoid"], "C": np.logspace(-3, 3, 5), "gamma": np.logspace(-3, 3, 5)}),
    "Decision Tree": (DecisionTreeClassifier(random_state=2), {
        "criterion": ["gini", "entropy"], "splitter": ["best", "random"], "max_depth": [2 * n for n in range(1, 10)],
        "max_features": ["sqrt"], "min_samples_leaf": [1, 2, 4], "min_samples_split": [2, 5, 10]}),
    "KNN": (KNeighborsClassifier(), {"n_neighbors": list(range(1, 11)), "algorithm": ["auto"], "p": [1, 2]}),
}
results["test_size"], results["train_size"], results["features"] = len(Y_test), len(Y_train), X.shape[1]
results["test_majority"] = max(Y_test.mean(), 1 - Y_test.mean())
results["models"] = {}
fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
for ax, (name, (model, grid)) in zip(axes, MODELS.items()):
    cv = GridSearchCV(model, grid, cv=10, n_jobs=4).fit(X_train, Y_train)
    cm = confusion_matrix(Y_test, cv.predict(X_test))
    results["models"][name] = {"cv": cv.best_score_, "test": cv.score(X_test, Y_test), "cm": cm.tolist(),
                               "params": {k: (float(v) if isinstance(v, np.floating) else v) for k, v in cv.best_params_.items()}}
    ConfusionMatrixDisplay(cm, display_labels=["Did not land", "Landed"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(name)
    ax.grid(False)
save("confusion")

scores = pd.DataFrame(results["models"]).T[["cv", "test"]].astype(float) * 100
ax = scores.plot(kind="bar", figsize=(12, 5.6), color=["#56B4E9", "#0072B2"], rot=0, width=0.7)
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", padding=2, fontsize=11)
ax.set(title="Classification Accuracy by Model", ylabel="Accuracy (%)", ylim=(0, 112))
ax.legend(["10-fold cross-validation", "Test set"], loc="upper left", bbox_to_anchor=(1, 1))
save("accuracy")

(OUT / "results.json").write_text(json.dumps(results, indent=1, default=float))
print(json.dumps({k: v for k, v in results.items() if k != "sql"}, indent=None, default=float))
for key, value in results["sql"].items():
    print(key, value["rows"])
