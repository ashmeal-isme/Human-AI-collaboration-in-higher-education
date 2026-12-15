"""
Reproduces the quantitative results in the final report.
Run from the repository root:  python analysis/analysis.py
Requires: pandas, scipy, numpy  (pip install pandas scipy numpy)
Input : data/anonymized_survey_data.csv  (22 responses, no identifiers)
Output: analysis/results/*.csv and a printed summary
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(ROOT, "data", "anonymized_survey_data.csv"))
OUT = os.path.join(ROOT, "analysis", "results")
os.makedirs(OUT, exist_ok=True)
n = len(df)

FREQ = {"Never": 1, "Rarely": 2, "Sometimes": 3, "Often": 4, "Always": 5}
AGREE = {"Strongly disagree": 1, "Disagree": 2, "Neutral": 3, "Agree": 4, "Strongly agree": 5}
EFFECT = {"Very negative": 1, "Somewhat negative": 2, "No effect": 3, "Somewhat positive": 4, "Very positive": 5}
USEFREQ = {"Rarely (a few times a semester)": 1, "Monthly": 2, "Weekly": 3, "Several times a week": 4, "Daily": 5}

def item(i):
    """Short item label from a grid column name 'Question [Item]'."""
    c = df.columns[i]
    return c.split("[")[1].rstrip("]") if "[" in c else c

def grid(cols, mapping):
    rows = []
    for i in cols:
        s = df.iloc[:, i].map(mapping)
        rows.append({"item": item(i), "M": round(s.mean(), 2), "SD": round(s.std(), 2),
                     "pct_low(1-2)": round(100 * (s <= 2).mean(), 1),
                     "pct_neutral(3)": round(100 * (s == 3).mean(), 1),
                     "pct_high(4-5)": round(100 * (s >= 4).mean(), 1),
                     "n_high": int((s >= 4).sum())})
    return pd.DataFrame(rows)

def alpha(X):
    k = X.shape[1]
    return k / (k - 1) * (1 - X.var(ddof=1).sum() / X.sum(axis=1).var(ddof=1))

# Column positions (0 = ResponseID) follow the questionnaire order
USE, HAB, EFF, ATT, ACC = range(12, 22), range(24, 28), range(28, 37), range(48, 54), range(41, 47)

use_t, hab_t, eff_t, att_t = grid(USE, FREQ), grid(HAB, AGREE), grid(EFF, AGREE), grid(ATT, AGREE)
for name, t in [("table_task_use", use_t), ("table_habits", hab_t), ("table_effects", eff_t), ("table_attitudes", att_t)]:
    t.to_csv(os.path.join(OUT, name + ".csv"), index=False)

# Acceptability
acc = pd.DataFrame({item(i): df.iloc[:, i].value_counts() for i in ACC}).T.fillna(0).astype(int)
acc.to_csv(os.path.join(OUT, "table_acceptability.csv"))

# Composite scores
augX = df.iloc[:, 12:19].apply(lambda c: c.map(FREQ))   # 7 augmenting tasks
autX = df.iloc[:, 19:22].apply(lambda c: c.map(FREQ))   # 3 automating tasks
conX = df.iloc[:, [32, 33, 34, 35, 36]].apply(lambda c: c.map(AGREE))  # 5 concern items
posX = df.iloc[:, 28:32].apply(lambda c: c.map(AGREE))  # 4 benefit items
aug, aut, con = augX.mean(axis=1), autX.mean(axis=1), conX.mean(axis=1)
eff = df.iloc[:, 37].map(EFFECT)
ver = df.iloc[:, 23].map(FREQ)
freq = df.iloc[:, 9].map(USEFREQ)

print(f"N = {n}")
print(f"Cronbach alpha: augmenting {alpha(augX):.2f}, automating {alpha(autX):.2f}, concerns {alpha(conX):.2f}, benefits {alpha(posX):.2f}")
print(f"Augmenting M={aug.mean():.2f} SD={aug.std():.2f}; Automating M={aut.mean():.2f} SD={aut.std():.2f}")
w = stats.wilcoxon(aug, aut)
print(f"Wilcoxon W={w.statistic:.1f}, p={w.pvalue:.2f}; aug>aut: {(aug>aut).sum()}, aut>aug: {(aug<aut).sum()}")
print(f"Respondents often/always on >=1 automating task: {(autX >= 4).any(axis=1).sum()}")
print(f"Both scores >= 3: {((aug>=3)&(aut>=3)).sum()}")

pairs = [("augmenting vs automating", aug, aut), ("automating vs concerns", aut, con),
         ("augmenting vs overall effect", aug, eff), ("augmenting vs concerns", aug, con),
         ("automating vs overall effect", aut, eff), ("frequency vs automating", freq, aut),
         ("frequency vs concerns", freq, con), ("verification vs concerns", ver, con)]
cors = []
for name, x, y in pairs:
    r = stats.spearmanr(x, y)
    cors.append({"pair": name, "rho": round(r.statistic, 2), "p": round(r.pvalue, 3)})
cors = pd.DataFrame(cors)
cors.to_csv(os.path.join(OUT, "table_correlations.csv"), index=False)
print(cors.to_string(index=False))

# Workflow groups (descriptive)
wf = df.iloc[:, 22]
g = pd.DataFrame({"workflow": wf, "augmenting": aug, "automating": aut, "concerns": con,
                  "overall_effect": eff, "verification": ver}).groupby("workflow").agg(["count", "mean"]).round(2)
g.to_csv(os.path.join(OUT, "table_workflow.csv"))

# Categorical summaries
cat_cols = {"year": 2, "field": 3, "gender": 4, "performance": 5, "tools": 7, "duration": 8,
            "frequency": 9, "access": 10, "challenge": 11, "workflow": 22, "policy": 38, "instructor_guidance": 39,
            "understanding_dishonesty": 40, "undisclosed_ai_submission": 47, "overall_effect": 37}
with open(os.path.join(OUT, "categorical_counts.txt"), "w", encoding="utf-8") as f:
    for name, i in cat_cols.items():
        s = df.iloc[:, i]
        vc = s.str.split(";").explode().value_counts() if name == "tools" else s.value_counts()
        f.write(f"## {name}  ({df.columns[i]})\n{vc.to_string()}\n\n")
print("Results written to", OUT)
