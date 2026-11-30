from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

STUDENT_KEYS = [
    "code_module",
    "code_presentation",
    "id_student"
]

COURSE_KEYS = [
    "code_module",
    "code_presentation"
]


def load_data(filename, **kwargs):
    return pd.read_csv(
        DATA_DIR / filename,
        na_values=["?"],
        **kwargs
    )


def prepare_students():
    students = load_data("studentInfo.csv")
    courses = load_data("courses.csv")
    registration = load_data("studentRegistration.csv")

    students = students.merge(
        courses,
        on=COURSE_KEYS,
        how="left",
        validate="many_to_one"
    )

    students = students.merge(
        registration,
        on=STUDENT_KEYS,
        how="left",
        validate="one_to_one"
    )

    students["cutoff"] = (
        students["module_presentation_length"] // 2
    )

    original_count = len(students)

    active = (
        students["date_unregistration"].isna()
        | (
            students["date_unregistration"]
            > students["cutoff"]
        )
    )

    registered = (
        students["date_registration"] <= students["cutoff"]
    )

    students = students[active & registered].copy()

    students["at_risk"] = (
        students["final_result"].isin(["Fail", "Withdrawn"])
    ).astype(int)

    print("Original records:", original_count)
    print("Excluded records:", original_count - len(students))
    print("Remaining records:", len(students))

    return students


if __name__ == "__main__":
    students = prepare_students()

    print("\nFinal result distribution:")
    print(students["final_result"].value_counts())

    print("\nBinary target distribution:")
    print(students["at_risk"].value_counts())

    print("\nBinary target percentages:")
    print(
        students["at_risk"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nSample records:")
    print(
        students[
            STUDENT_KEYS
            + ["cutoff", "final_result", "at_risk"]
        ].head(10)
    )

    print("\nDuplicate student-course records:")
    print(students.duplicated(STUDENT_KEYS).sum())

    print("\nMissing cutoff values:")
    print(students["cutoff"].isna().sum())