"""EduPulse — прототип AI-компонента «Сервіс прогнозування ризику» (ПР-6).

Задача: бінарна класифікація — чи завершить студент курс неуспішно (failed = 1).
Модель: логістична регресія (scikit-learn) з балансуванням класів.
Вихід: імовірність ризику, рівень (низький / середній / високий),
3 головні фактори та рекомендована дія для Decision Engine.

Автор: Данюк Владислав, гр. 242/2
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["prior_gpa", "logins_per_week", "hours_per_week", "submitted_share",
           "late_submissions", "avg_grade", "quiz_avg", "forum_posts",
           "days_since_last_login", "live_attendance"]
CATEGORICAL = ["study_form", "is_working"]
TARGET = "failed"

# Ключові ознаки: без них прогноз не робиться (DP-03)
KEY_FEATURES = ["logins_per_week", "submitted_share", "avg_grade", "days_since_last_login"]

# Пороги, обґрунтовані в ПР-7
HIGH = 0.70     # високий ризик -> автоматично в чергу куратора
MEDIUM = 0.40   # 0.40–0.69 -> перевірка куратором; < 0.40 -> без дій

LABELS_UA = {
    "prior_gpa": "середній бал за попередній семестр",
    "logins_per_week": "входи на платформу за тиждень",
    "hours_per_week": "години на платформі за тиждень",
    "submitted_share": "частка зданих завдань",
    "late_submissions": "кількість запізнених здач",
    "avg_grade": "середня оцінка за завдання",
    "quiz_avg": "середній бал тестів",
    "forum_posts": "дописи на форумі",
    "days_since_last_login": "днів від останнього входу",
    "live_attendance": "відвідування онлайн-пар",
    "study_form_заочна": "заочна форма навчання",
    "study_form_денна": "денна форма навчання",
    "is_working_так": "працює",
    "is_working_ні": "не працює",
}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Підготовка даних: видалення дублікатів повторного імпорту з LMS."""
    return df.drop_duplicates(subset=["student_id", "course_id"]).reset_index(drop=True)


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    clf = LogisticRegression(class_weight="balanced", max_iter=1000, C=1.0)
    return Pipeline([("pre", pre), ("clf", clf)])


def risk_level(p: float) -> str:
    if p >= HIGH:
        return "високий"
    if p >= MEDIUM:
        return "середній"
    return "низький"


def action_for(level: str) -> str:
    return {"високий": "черга куратора (пріоритет)",
            "середній": "перевірка куратором",
            "низький": "без дій"}[level]


def data_sufficient(row: pd.Series) -> bool:
    """DP-03: прогноз лише якщо всі ключові ознаки присутні."""
    return all(pd.notna(row.get(f)) for f in KEY_FEATURES)


def fallback_rule(row: pd.Series) -> str:
    """Резервні правила, коли модель недоступна (ПР-5, ПР-7)."""
    flags = 0
    flags += row["days_since_last_login"] >= 10
    flags += row["submitted_share"] < 0.5
    flags += row["avg_grade"] < 60
    return "високий" if flags >= 2 else ("середній" if flags == 1 else "низький")


def top_factors(model: Pipeline, X: pd.DataFrame, k: int = 3) -> list[list[str]]:
    """Пояснення: внесок ознаки = коефіцієнт * стандартизоване значення."""
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    Z = pre.transform(X)
    Z = Z.toarray() if hasattr(Z, "toarray") else Z
    names = list(NUMERIC) + list(pre.named_transformers_["cat"].get_feature_names_out(CATEGORICAL))
    contrib = Z * clf.coef_[0]
    out = []
    for row in contrib:
        idx = np.argsort(row)[::-1][:k]
        out.append([f"{LABELS_UA.get(names[i], names[i])} ({row[i]:+.2f})" for i in idx if row[i] >= 0.05])
    return out


def safety_override(row: pd.Series, level: str) -> tuple[str, str]:
    """Правила безпеки поверх моделі (додано за результатами ПР-7).

    Модель погано бачить раптовий спад активності та «активних, але слабких»
    студентів, тому ці випадки щонайменше відправляються на перевірку людині.
    """
    if level != "низький":
        return level, ""
    if row["days_since_last_login"] >= 10:
        return "середній", "правило R1: не заходив >= 10 днів"
    if row["avg_grade"] < 60:
        return "середній", "правило R2: середня оцінка < 60"
    return level, ""


def predict(model: Pipeline, df: pd.DataFrame, use_rules: bool = False) -> pd.DataFrame:
    """Повний вихід компонента для Decision Engine."""
    res = []
    X = df[NUMERIC + CATEGORICAL]
    probs = model.predict_proba(X)[:, 1]
    factors = top_factors(model, X)
    for (_, row), p, f in zip(df.iterrows(), probs, factors):
        if not data_sufficient(row):
            res.append({"risk_prob": None, "risk_level": "недостатньо даних",
                        "action": "не прогнозувати, повідомити куратора", "factors": "", "rule": ""})
            continue
        lvl = risk_level(p)
        rule = ""
        if use_rules:
            lvl, rule = safety_override(row, lvl)
        res.append({"risk_prob": round(float(p), 2), "risk_level": lvl,
                    "action": action_for(lvl), "factors": "; ".join(f), "rule": rule})
    return pd.DataFrame(res, index=df.index)
