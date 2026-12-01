
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("student_attendance.csv")

sns.set_style("whitegrid")

# Graph 1: Current Attendance Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Current_Attendance"], bins=15, kde=True)
plt.title("Current Attendance Distribution")
plt.xlabel("Attendance Percentage")
plt.ylabel("Number of Students")
plt.show()

# Graph 2: Next Month Status
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Next_Month_Status")
plt.title("Next Month Attendance Risk")
plt.xlabel("Attendance Status")
plt.ylabel("Number of Students")
plt.show()

# Graph 3: Current vs Next Month Attendance
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Current_Attendance",
    y="Next_Month_Attendance",
    hue="Next_Month_Status"
)
plt.title("Current vs Next Month Attendance")
plt.show()

# Graph 4: Absences vs Next Month Attendance
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Absences_Last_Month",
    y="Next_Month_Attendance",
    hue="Next_Month_Status"
)
plt.title("Absences vs Next Month Attendance")
plt.show()

print("Updated EDA completed successfully!")
