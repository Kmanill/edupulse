"""Генерація синтетичного набору даних EduPulse.

Кожен рядок — один студент на одному курсі станом на кінець 6-го тижня
16-тижневого семестру (агреговані дані з LMS Moodle за тижні 1–6).
Цільова змінна failed: 1 — студент не склав курс або покинув його.

Автор: Данюк Владислав, гр. 242/2
"""
import numpy as np
import pandas as pd

SEED = 242
N = 800


def generate(n: int = N, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    groups = ["241/1", "241/2", "242/1", "242/2", "243/1"]
    courses = ["CS201", "CS205", "AI210"]

    study_form = rng.choice(["денна", "заочна"], size=n, p=[0.75, 0.25])
    is_working = np.where(study_form == "заочна",
                          rng.random(n) < 0.7, rng.random(n) < 0.25)

    # приховані фактори: підготовка та залученість
    ability = rng.normal(0, 1, n)
    engagement = rng.normal(0, 1, n) - 0.35 * is_working

    prior_gpa = np.clip(76 + 9 * ability + rng.normal(0, 4, n), 60, 100).round(1)
    logins = np.clip(4.5 + 2.0 * engagement + rng.normal(0, 1.2, n), 0, 15).round(1)
    hours = np.clip(5 + 2.2 * engagement + 0.8 * ability + rng.normal(0, 1.5, n), 0, 20).round(1)
    submitted = np.clip(0.78 + 0.15 * engagement + 0.05 * ability + rng.normal(0, 0.08, n), 0, 1).round(2)
    late = np.clip(np.round(rng.poisson(np.exp(0.4 - 0.6 * engagement))), 0, 10).astype(int)
    avg_grade = np.clip(72 + 10 * ability + 4 * engagement + rng.normal(0, 7, n), 0, 100).round(1)
    quiz_avg = np.clip(70 + 11 * ability + 3 * engagement + rng.normal(0, 9, n), 0, 100).round(1)
    forum = np.clip(rng.poisson(np.exp(0.6 + 0.5 * engagement)), 0, 30).astype(int)
    days_last = np.clip(np.round(rng.exponential(np.exp(0.8 - 0.7 * engagement))), 0, 42).astype(int)
    live_att = np.clip(0.75 + 0.15 * engagement - 0.15 * is_working + rng.normal(0, 0.1, n), 0, 1).round(2)

    # імовірність неуспішності (справжня, невідома моделі)
    z = (-1.7 - 1.0 * ability - 1.2 * engagement + 0.5 * is_working
         + 0.06 * (days_last - 3) + rng.normal(0, 0.6, n))
    p_fail = 1 / (1 + np.exp(-z))
    failed = (rng.random(n) < p_fail).astype(int)

    df = pd.DataFrame({
        "student_id": [f"S-{i:04d}" for i in range(1, n + 1)],
        "group": rng.choice(groups, size=n),
        "course_id": rng.choice(courses, size=n),
        "study_form": study_form,
        "is_working": np.where(is_working, "так", "ні"),
        "prior_gpa": prior_gpa,
        "logins_per_week": logins,
        "hours_per_week": hours,
        "submitted_share": submitted,
        "late_submissions": late,
        "avg_grade": avg_grade,
        "quiz_avg": quiz_avg,
        "forum_posts": forum,
        "days_since_last_login": days_last,
        "live_attendance": live_att,
        "failed": failed,
    })

    # реалістичні проблеми якості даних (див. ПР-2)
    miss_quiz = rng.random(n) < 0.05                      # не відкривав жодного тесту
    df.loc[miss_quiz, "quiz_avg"] = np.nan
    miss_live = (df.study_form == "заочна") & (rng.random(n) < 0.30)  # онлайн-пари не фіксуються
    df.loc[miss_live, "live_attendance"] = np.nan
    dup_idx = rng.choice(n, size=12, replace=False)       # повторний імпорт з LMS
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)
    return df


if __name__ == "__main__":
    data = generate()
    data.to_csv("data/students_week6.csv", index=False)
    print(data.shape, "частка неуспішних:", round(data.failed.mean(), 3))
