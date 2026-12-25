"""Make up people who signed up for online courses, and what they said after the first week."""

import numpy as np
import pandas as pd

TEACHING = ["clear_lessons", "video_quality", "useful_exercises", "right_pace"]
PLATFORM = ["easy_signup", "fast_app", "easy_to_search"]


def make_data(students: int = 14_000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return sign-ups and first-week surveys. Both have one row per student and course."""
    rng = np.random.default_rng(seed)
    courses = pd.DataFrame({"course": np.arange(60), "hours": rng.gamma(4, 6, 60).round(1) + 2, "quality": rng.normal(0, 0.6, 60)})
    student = np.repeat(np.arange(students), rng.choice([1, 2, 3, 4], students, p=[0.6, 0.25, 0.1, 0.05]))
    n = len(student)
    course = rng.integers(0, len(courses), n)
    hours, quality = courses["hours"].to_numpy()[course], courses["quality"].to_numpy()[course]

    age = np.clip(rng.gamma(9, 4, students), 16, 80).astype(int)[student]
    employer_pays = rng.random(n) < 0.35
    mood = rng.normal(0, 0.7, students)[student]  # some people quit everything, others nothing
    teaching = quality + rng.normal(0, 0.8, n)
    platform = rng.normal(0, 1, n)
    started = rng.random(n) > 0.18
    wait = np.where(started, rng.geometric(0.3, n) - 1, np.nan)

    z = -0.75 + mood - 0.35 * platform - 0.08 * (age - 35) / 10 + 1.5 * ~started + 0.08 * np.nan_to_num(wait)
    # People who pay for themselves leave poor courses. People sent by an employer mostly run out of time.
    z += np.where(employer_pays, -0.15 * teaching + 0.05 * (hours - 26) - 0.5, -1.1 * teaching)
    signups = pd.DataFrame(
        {
            "student": student,
            "course": course,
            "age": age,
            "paid_by": np.where(employer_pays, "employer", "self"),
            "device": rng.choice(["phone", "laptop", "tablet"], n, p=[0.45, 0.45, 0.1]),
            "hours": hours,
            "days_to_first_lesson": wait,  # empty when the student has not started
            "dropped_out": (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int),
        }
    ).drop_duplicates(["student", "course"])

    def answer(feeling: np.ndarray) -> np.ndarray:
        return np.clip(np.round(3.4 + 0.9 * feeling + rng.normal(0, 0.7, n)), 1, 5).astype(int)

    survey = pd.DataFrame({"student": student, "course": course} | {q: answer(teaching) for q in TEACHING} | {q: answer(platform) for q in PLATFORM})
    survey = survey.drop_duplicates(["student", "course"])
    return signups.reset_index(drop=True), survey.sample(frac=1, random_state=seed).reset_index(drop=True)
