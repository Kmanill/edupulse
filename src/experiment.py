"""Навчання, тестування та оцінювання прототипу (ПР-6, ПР-7).

Запуск з кореня репозиторію: python src/experiment.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, "src")
import risk_model as rm  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 90)

if not Path("data/students_week6.csv").exists():
    import generate_data
    generate_data.generate().to_csv("data/students_week6.csv", index=False)
raw = pd.read_csv("data/students_week6.csv")
df = rm.clean(raw)
print("Записів до/після очищення:", len(raw), len(df))
print("Частка failed:", round(df.failed.mean(), 3))

train, test = train_test_split(df, test_size=0.25, stratify=df.failed, random_state=42)
Xtr, ytr = train[rm.NUMERIC + rm.CATEGORICAL], train.failed
Xte, yte = test[rm.NUMERIC + rm.CATEGORICAL], test.failed
print("train/test:", len(train), len(test))

model = rm.build_pipeline().fit(Xtr, ytr)
rf = Pipeline([("pre", rm.build_pipeline().named_steps["pre"]),
               ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                              class_weight="balanced", random_state=42))]).fit(Xtr, ytr)


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, p)}


p_lr = model.predict_proba(Xte)[:, 1]
p_rf = rf.predict_proba(Xte)[:, 1]
# базова лінія — резервні правила
rule = test.apply(rm.fallback_rule, axis=1)
rule_pred = (rule != "низький").astype(int)
base = {"accuracy": accuracy_score(yte, rule_pred), "precision": precision_score(yte, rule_pred),
        "recall": recall_score(yte, rule_pred), "f1": f1_score(yte, rule_pred), "roc_auc": float("nan")}
comp = pd.DataFrame({"Логістична регресія": metrics(yte, p_lr),
                     "Random Forest": metrics(yte, p_rf),
                     "Резервні правила": base}).T.round(3)
print("\nПорівняння підходів (поріг 0.5):\n", comp)

cm = confusion_matrix(yte, (p_lr >= 0.5).astype(int))
print("\nМатриця помилок LR (поріг 0.5) [[TN FP][FN TP]]:\n", cm)

# аналіз порогів
rows = []
for thr in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    m = metrics(yte, p_lr, thr)
    rows.append({"поріг": thr, "precision": m["precision"], "recall": m["recall"],
                 "f1": m["f1"], "позначено": int((p_lr >= thr).sum())})
thr_df = pd.DataFrame(rows).round(3)
print("\nАналіз порогів:\n", thr_df)

# смуги рішень
band = pd.cut(p_lr, [-0.01, rm.MEDIUM, rm.HIGH, 1.01], labels=["низький", "середній", "високий"])
band_df = pd.DataFrame({"band": band, "y": yte.values}).groupby("band", observed=False).agg(
    студентів=("y", "size"), частка_failed=("y", "mean")).round(3)
print("\nСмуги рішень на тестовій вибірці:\n", band_df)

# справедливість за формою навчання
fair = []
for form in ["денна", "заочна"]:
    msk = (test.study_form == form).values
    m = metrics(yte[msk], p_lr[msk])
    fair.append({"форма": form, "n": int(msk.sum()), "recall": m["recall"], "precision": m["precision"]})
fair_df = pd.DataFrame(fair).round(3)
print("\nЯкість за формою навчання:\n", fair_df)

coef = pd.Series(model.named_steps["clf"].coef_[0],
                 index=rm.NUMERIC + list(model.named_steps["pre"].named_transformers_["cat"]
                                         .get_feature_names_out(rm.CATEGORICAL))).sort_values()
print("\nКоефіцієнти моделі:\n", coef.round(3))

# ---------- Тестові приклади ----------
cases = pd.read_csv("data/test_cases.csv")
out = rm.predict(model, cases)
res = pd.concat([cases[["case_id", "description", "expected"]], out], axis=1)


def ok(r):
    if r.expected == "недостатньо даних":
        return r.risk_level == "недостатньо даних"
    return r.risk_level == r.expected


res["correct"] = res.apply(ok, axis=1).map({True: "так", False: "ні"})
print("\nТестові приклади:\n", res[["case_id", "expected", "risk_prob", "risk_level", "correct", "factors"]])
print("Правильно:", (res.correct == "так").sum(), "з", len(res))

# модель недоступна -> резервні правила для тих самих прикладів
fb = cases.apply(lambda r: rm.fallback_rule(r) if rm.data_sufficient(r) else "недостатньо даних", axis=1)
print("\nРезервні правила на прикладах:", list(fb))

# ---------- Гібрид: модель + правила безпеки (ПР-7) ----------
out_h = rm.predict(model, cases, use_rules=True)
res_h = pd.concat([cases[["case_id", "expected"]], out_h[["risk_prob", "risk_level", "rule"]]], axis=1)
res_h["correct"] = res_h.apply(ok, axis=1).map({True: "так", False: "ні"})
print("\nГібрид на прикладах:\n", res_h)
print("Правильно (гібрид):", (res_h.correct == "так").sum(), "з", len(res_h))
th = rm.predict(model, test, use_rules=True)
flag_model = (p_lr >= rm.MEDIUM).astype(int)
flag_h = (th.risk_level.isin(["середній", "високий"])).astype(int).values
hyb = pd.DataFrame({
    "Лише модель (поріг 0.40)": {"precision": precision_score(yte, flag_model), "recall": recall_score(yte, flag_model),
                                 "f1": f1_score(yte, flag_model), "позначено": int(flag_model.sum())},
    "Модель + правила R1, R2": {"precision": precision_score(yte, flag_h), "recall": recall_score(yte, flag_h),
                                "f1": f1_score(yte, flag_h), "позначено": int(flag_h.sum())}}).T.round(3)
print("\nПозначення для людини на тестовій вибірці:\n", hyb)

Path("results").mkdir(exist_ok=True)
hyb.to_csv("results/hybrid_vs_model.csv")
res_h.to_csv("results/test_cases_hybrid.csv", index=False)
res.to_csv("results/test_cases_results.csv", index=False)
comp.to_csv("results/model_comparison.csv")
thr_df.to_csv("results/threshold_analysis.csv", index=False)
band_df.to_csv("results/decision_bands.csv")
fair_df.to_csv("results/fairness_by_study_form.csv", index=False)
json.dump({"lr_test_metrics_thr05": {k: round(v, 3) for k, v in metrics(yte, p_lr).items()},
           "confusion_matrix_thr05": cm.tolist(), "n_train": len(train), "n_test": len(test),
           "n_raw": len(raw), "n_clean": len(df)},
          open("results/metrics.json", "w"), ensure_ascii=False, indent=2)
