import pandas as pd
import numpy as np

from preprocess import (
    load_data,
    prepare_students,
    STUDENT_KEYS,
    COURSE_KEYS
)


def engagement_features(students):
    print("Processing engagement and interaction data...")

    vle = load_data("vle.csv")

    vle = vle[
        COURSE_KEYS + ["id_site", "activity_type"]
    ]

    activity = load_data("studentVle.csv")

    activity = activity.merge(
        students[STUDENT_KEYS + ["cutoff"]],
        on=STUDENT_KEYS,
        how="inner"
    )

    activity = activity[
        activity["date"] <= activity["cutoff"]
    ].copy()

    activity = activity.merge(
        vle,
        on=COURSE_KEYS + ["id_site"],
        how="left",
        validate="many_to_one"
    )

    engagement = activity.groupby(STUDENT_KEYS).agg(
        total_clicks=("sum_click", "sum"),
        active_days=("date", "nunique"),
        unique_resources=("id_site", "nunique")
    ).reset_index()

    engagement["avg_daily_clicks"] = (
        engagement["total_clicks"]
        / engagement["active_days"]
    )

    forum = activity[
        activity["activity_type"] == "forumng"
    ]

    interaction = forum.groupby(STUDENT_KEYS).agg(
        forum_clicks=("sum_click", "sum"),
        forum_active_days=("date", "nunique")
    ).reset_index()

    return engagement, interaction


def assessment_features(students):
    print("Processing assessment data...")

    assessments = load_data("assessments.csv")
    submissions = load_data("studentAssessment.csv")

    assessments = assessments[
        assessments["assessment_type"] != "Exam"
    ].copy()

    scheduled = students[
        STUDENT_KEYS + ["cutoff"]
    ].merge(
        assessments,
        on=COURSE_KEYS,
        how="inner"
    )

    scheduled = scheduled[
        scheduled["date"] <= scheduled["cutoff"]
    ].copy()

    scheduled = scheduled.merge(
        submissions,
        on=["id_assessment", "id_student"],
        how="left",
        validate="one_to_one"
    )

    scheduled["submitted"] = (
        scheduled["date_submitted"].notna()
        & (
            scheduled["date_submitted"]
            <= scheduled["cutoff"]
        )
    )

    scheduled["late"] = (
        scheduled["submitted"]
        & (
            scheduled["date_submitted"]
            > scheduled["date"]
        )
    )

    scheduled["early_score"] = scheduled[
        "score"
    ].where(scheduled["submitted"])

    features = scheduled.groupby(STUDENT_KEYS).agg(
        assessment_count=("submitted", "sum"),
        avg_score=("early_score", "mean"),
        max_score=("early_score", "max"),
        min_score=("early_score", "min"),
        score_std=("early_score", "std"),
        late_submissions=("late", "sum"),
        due_assessments=("id_assessment", "nunique")
    ).reset_index()

    features["submission_rate"] = (
        features["assessment_count"]
        / features["due_assessments"]
    )

    features["has_assessment"] = (
        features["avg_score"].notna()
    ).astype(int)

    return features


def build_features():
    students = prepare_students()

    engagement, interaction = engagement_features(
        students
    )

    assessments = assessment_features(students)

    dataset = students[
        STUDENT_KEYS + ["at_risk"]
    ].copy()

    for features in [
        engagement,
        interaction,
        assessments
    ]:
        dataset = dataset.merge(
            features,
            on=STUDENT_KEYS,
            how="left",
            validate="one_to_one"
        )

    feature_columns = [
        column for column in dataset.columns
        if column not in STUDENT_KEYS + ["at_risk"]
    ]

    dataset[feature_columns] = (
        dataset[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    print("\nFeature dataset shape:")
    print(dataset.shape)

    print("\nMissing values:")
    print(dataset.isna().sum())

    print("\nDuplicate records:")
    print(dataset.duplicated(STUDENT_KEYS).sum())

    print("\nFeature summary:")
    print(dataset[feature_columns].describe().round(2).T)

    return dataset


if __name__ == "__main__":
    from pathlib import Path

    dataset = build_features()

    output = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "processed_features.csv"
    )

    dataset.to_csv(output, index=False)

    print("\nSaved feature dataset to:")
    print(output)