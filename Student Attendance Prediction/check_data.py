
import pandas as pd

# Load dataset
df = pd.read_csv("student_attendance.csv")

# Display first 5 records
print("\nFirst 5 Students:")
print(df.head())

# Dataset information
print("\nDataset Information:")
print(df.info())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Attendance status distribution
print("\nAttendance Status Distribution:")
print(df["Attendance_Status"].value_counts())
