
import pandas as pd
import numpy as np

np.random.seed(42)

n = 1000

# Generate historical student information
current_attendance = np.random.randint(40, 101, n)
previous_attendance = np.clip(
    current_attendance + np.random.randint(-15, 16, n),
    30, 100
)

absences = np.random.randint(0, 16, n)
study_hours = np.round(np.random.uniform(0.5, 8, n), 1)
assignment_score = np.random.randint(30, 101, n)
previous_marks = np.random.randint(30, 101, n)
internal_marks = np.random.randint(25, 101, n)

# Simulate next month's attendance
next_attendance = (
    0.65 * current_attendance
    + 0.20 * previous_attendance
    + 0.15 * 75
    - 0.7 * absences
    + np.random.normal(0, 6, n)
)

next_attendance = np.clip(
    np.round(next_attendance), 0, 100
).astype(int)

# Create DataFrame
df = pd.DataFrame({
    "Student_ID": range(1001, 1001 + n),
    "Current_Attendance": current_attendance,
    "Previous_Attendance": previous_attendance,
    "Absences_Last_Month": absences,
    "Study_Hours": study_hours,
    "Assignment_Score": assignment_score,
    "Previous_Semester_Marks": previous_marks,
    "Internal_Marks": internal_marks,
    "Next_Month_Attendance": next_attendance
})

# Target variable
df["Next_Month_Status"] = np.where(
    df["Next_Month_Attendance"] >= 75,
    "Safe",
    "At Risk"
)

df.to_csv("student_attendance.csv", index=False)

print("Updated dataset created successfully!")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nStatus Distribution:")
print(df["Next_Month_Status"].value_counts())
