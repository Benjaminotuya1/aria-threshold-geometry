"""
010 - gradient-boosted surrogate and SHAP attribution.

Trains XGBoost on the states in results/surrogate_data.csv to predict the
trans-wall escape conductance G (regression) and residual-ring integrity
(binary), evaluates with 5-fold cross-validation, and attributes the
predictions with TreeSHAP.

Outputs
    results/surrogate_metrics.json
    results/shap_importance.csv
    results/shap_ring_importance.csv
    figures/Fig4_surrogate.png / .pdf
    figures/FigS4_ring_shap.png / .pdf
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import shap
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, roc_auc_score
from xgboost import XGBRegressor, XGBClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "legend.frameon": False, "savefig.dpi": 400,
})

FEATS = ["f", "rd_frac", "aspect", "phi"]
LABEL = {"f": "thickness $f$", "rd_frac": "size $r_d/t$",
         "aspect": "elongation", "phi": "burden $\\phi$"}

df = pd.read_csv(os.path.join(RES, "surrogate_data.csv"))
df = df.dropna()
X = df[FEATS].values
y = df["G"].values
yring = df["ring"].values

print(f"{len(df)} states, {df.groupby(['f','rd_frac','aspect']).ngroups} geometries")

REG = dict(n_estimators=500, learning_rate=0.05, max_depth=4, subsample=0.9,
           colsample_bytree=0.9, min_child_weight=2, reg_lambda=1.0,
           objective="reg:squarederror", n_jobs=4, random_state=0)


def cv_regression(cols, seed=0):
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    Xi = df[cols].values
    for tr, te in kf.split(Xi):
        m = XGBRegressor(**REG)
        m.fit(Xi[tr], y[tr])
        oof[te] = m.predict(Xi[te])
    return oof, r2_score(y, oof), float(np.sqrt(mean_squared_error(y, oof)))


ablation = {}
for name, cols in [("phi", ["phi"]),
                   ("phi+f", ["phi", "f"]),
                   ("phi+f+rd", ["phi", "f", "rd_frac"]),
                   ("all", FEATS)]:
    oof, r2, rmse = cv_regression(cols)
    ablation[name] = dict(r2=float(r2), rmse=rmse, cols=cols)
    print(f"  {name:10s} R2={r2:.4f}  RMSE={rmse:.4f}")

oof_full, r2_full, rmse_full = cv_regression(FEATS)

# performance in the burden range that carries the clinical argument
m_low = df["phi"].values <= 0.60
r2_low = float(r2_score(y[m_low], oof_full[m_low]))
rmse_low = float(np.sqrt(mean_squared_error(y[m_low], oof_full[m_low])))
print(f"  phi<=0.60   R2={r2_low:.4f}  RMSE={rmse_low:.4f}  (n={m_low.sum()})")

# external check: the structured 15-condition sweep was never used for training
with open(os.path.join(RES, "sweep.json")) as fh:
    SW = json.load(fh)
ext = []
for key, v in SW.items():
    for r in v["rows"]:
        ext.append((v["f"], v["rd_frac"], 1.0, r["phi"], r["G"]))
ext = np.array(ext)
ext = ext[np.isfinite(ext).all(axis=1)]

# reference: a single global threshold curve ignores geometry entirely
phi_only_mean = df.groupby("phi")["G"].transform("mean").values
r2_phi_mean = float(r2_score(y, phi_only_mean))

# ---------------- ring classifier ----------------
kf = KFold(n_splits=5, shuffle=True, random_state=0)
oof_p = np.zeros(len(yring))
for tr, te in kf.split(X):
    c = XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=3,
                      subsample=0.9, colsample_bytree=0.9, n_jobs=4,
                      random_state=0, eval_metric="logloss")
    c.fit(X[tr], yring[tr])
    oof_p[te] = c.predict_proba(X[te])[:, 1]
auc_ring = float(roc_auc_score(yring, oof_p))
acc_ring = float(((oof_p > 0.5) == yring).mean())
print(f"  ring classifier AUC={auc_ring:.4f} acc={acc_ring:.4f}  "
      f"(base rate {yring.mean():.3f})")

# ---------------- SHAP ----------------
reg = XGBRegressor(**REG)
reg.fit(X, y)
pred_ext = reg.predict(ext[:, :4])
r2_ext = float(r2_score(ext[:, 4], pred_ext))
rmse_ext = float(np.sqrt(mean_squared_error(ext[:, 4], pred_ext)))
print(f"  external (sweep) R2={r2_ext:.4f} RMSE={rmse_ext:.4f} n={len(ext)}")
expl = shap.TreeExplainer(reg)
sv = expl.shap_values(X)
imp = pd.DataFrame({"feature": FEATS,
                    "mean_abs_shap": np.abs(sv).mean(axis=0)})
imp["share"] = imp.mean_abs_shap / imp.mean_abs_shap.sum()
imp = imp.sort_values("mean_abs_shap", ascending=False)
imp.to_csv(os.path.join(RES, "shap_importance.csv"), index=False)
print(imp.to_string(index=False))

clf = XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=3,
                    subsample=0.9, colsample_bytree=0.9, n_jobs=4,
                    random_state=0, eval_metric="logloss")
clf.fit(X, yring)
sv_ring = shap.TreeExplainer(clf).shap_values(X)
imp_ring = pd.DataFrame({"feature": FEATS,
                         "mean_abs_shap": np.abs(sv_ring).mean(axis=0)})
imp_ring["share"] = imp_ring.mean_abs_shap / imp_ring.mean_abs_shap.sum()
imp_ring = imp_ring.sort_values("mean_abs_shap", ascending=False)
imp_ring.to_csv(os.path.join(RES, "shap_ring_importance.csv"), index=False)

metrics = dict(n_states=int(len(df)),
               n_geometries=int(df.groupby(['f', 'rd_frac', 'aspect']).ngroups),
               r2_cv=float(r2_full), rmse_cv=float(rmse_full),
               r2_cv_low=r2_low, rmse_cv_low=rmse_low,
               n_low=int(m_low.sum()),
               r2_external=float(r2_ext), rmse_external=float(rmse_ext),
               n_external=int(len(ext)),
               r2_phi_only_mean=r2_phi_mean,
               ablation={k: dict(r2=v["r2"], rmse=v["rmse"], cols=v["cols"])
                         for k, v in ablation.items()},
               ring_auc=auc_ring, ring_accuracy=acc_ring,
               ring_base_rate=float(yring.mean()),
               shap_share={r.feature: float(r.share) for r in imp.itertuples()},
               shap_ring_share={r.feature: float(r.share) for r in imp_ring.itertuples()})
json.dump(metrics, open(os.path.join(RES, "surrogate_metrics.json"), "w"), indent=1)

# ---------------- figure 4 ----------------
fig = plt.figure(figsize=(6.6, 2.5))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.6], wspace=0.45)

axA = fig.add_subplot(gs[0])
axA.scatter(y, oof_full, s=3.5, c="#1b3a6b", alpha=0.35, lw=0)
axA.plot([0, 1], [0, 1], "-", color="#a8452f", lw=0.9)
axA.set_xlabel("solved  $G/G_0$")
axA.set_ylabel("surrogate  $G/G_0$")
axA.set_xlim(0, 1.02)
axA.set_ylim(-0.03, 1.05)
axA.text(0.5, 0.06, f"$R^2$ = {r2_full:.3f}\nRMSE = {rmse_full:.3f}",
         transform=axA.transAxes, ha="center", fontsize=7)
axA.set_title("A   emulator", loc="left", fontsize=8.5)

axC = fig.add_subplot(gs[1])
order = list(imp.feature)
sh = sv[:, [FEATS.index(k) for k in order]]
for row, feat in enumerate(order):
    v = sh[:, row]
    lo, hi = np.percentile(v, [5, 95])
    axC.plot([lo, hi], [row, row], color="0.55", lw=0.8, zorder=1)
    rng = np.random.default_rng(row)
    axC.scatter(v, row + rng.uniform(-0.16, 0.16, v.size), s=2.0,
                c=df[feat].values, cmap="viridis", alpha=0.5, lw=0)
axC.axvline(0, color="0.3", lw=0.7)
axC.set_yticks(range(len(order)))
axC.set_yticklabels([LABEL[k] for k in order], fontsize=7)
axC.set_xlabel("SHAP value for $G/G_0$  (MPa$^{-1}$ equiv.)".replace(" (MPa$^{-1}$ equiv.)", ""))
axC.set_ylim(-0.6, len(order) - 0.4)
axC.set_title("B   attribution", loc="left", fontsize=8.5)

fig.savefig(os.path.join(FIG, "Fig4_surrogate.png"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "Fig4_surrogate.pdf"), bbox_inches="tight")
plt.close(fig)

# ---------------- figure S4 ----------------
from sklearn.metrics import roc_curve
fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.3))
fpr, tpr, _ = roc_curve(yring, oof_p)
ax[0].plot(fpr, tpr, color="#1b3a6b", lw=1.2)
ax[0].plot([0, 1], [0, 1], "--", color="0.6", lw=0.8)
ax[0].set_xlabel("false-positive rate")
ax[0].set_ylabel("true-positive rate")
ax[0].set_xlim(0, 1)
ax[0].set_ylim(0, 1.02)
ax[0].set_title(f"A   ring integrity, AUC = {auc_ring:.3f}", loc="left", fontsize=8.5)

order_r = list(imp_ring.feature)
ax[1].barh(range(len(order_r)), imp_ring.mean_abs_shap.values, color="#3f6f9f", height=0.6)
ax[1].set_yticks(range(len(order_r)))
ax[1].set_yticklabels([LABEL[k] for k in order_r], fontsize=7)
ax[1].invert_yaxis()
ax[1].set_xlabel("mean |SHAP|  (ring integrity)")
ax[1].set_title("B   ring attribution", loc="left", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "FigS4_ring_shap.png"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "FigS4_ring_shap.pdf"), bbox_inches="tight")
plt.close(fig)
print("figures written")