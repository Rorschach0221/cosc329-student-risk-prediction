from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

files = [
    "courses.csv",
    "studentInfo.csv",
    "studentRegistration.csv",
    "assessments.csv",
    "studentAssessment.csv",
    "vle.csv",
    "studentVle.csv"
]

for file in files:
    df = pd.read_csv(DATA_DIR / file)

    print(f"\n{'=' * 50}")
    print(file)
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(df.head())
    print("\nMissing values:")
    print(df.isnull().sum())

students = pd.read_csv(DATA_DIR / "studentInfo.csv")

print("\nFinal result distribution:")
print(students["final_result"].value_counts())

print("\nFinal result percentages:")
print(
    students["final_result"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nNumber of unique students:")
print(students["id_student"].nunique())

print("\nNumber of courses:")
print(students["code_module"].nunique())