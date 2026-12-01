
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Student Attendance Prediction",
    page_icon="🎓",
    layout="wide"
)

# Load trained model and dataset
model_path = Path("model/best_model.pkl")
data_path = Path("student_attendance.csv")

if not model_path.exists():
    st.error("Trained model not found. Run train_model.py first.")
    st.stop()

model = joblib.load(model_path)
df = pd.read_csv(data_path)

# Title
st.title("🎓 Student Attendance Prediction System")
st.write("Predict whether a student may be at risk of low attendance next month.")

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "Predict Attendance", "Student Dataset", "About Project"]
)

# Dashboard
if page == "Dashboard":

    st.header("Project Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Students", len(df))
    col2.metric(
        "Safe Students",
        (df["Next_Month_Status"] == "Safe").sum()
    )
    col3.metric(
        "At Risk Students",
        (df["Next_Month_Status"] == "At Risk").sum()
    )

    st.subheader("Attendance Status Distribution")

    status_counts = df["Next_Month_Status"].value_counts()
    st.bar_chart(status_counts)

    st.subheader("Current vs Next Month Attendance")

    st.scatter_chart(
        df,
        x="Current_Attendance",
        y="Next_Month_Attendance",
        color="Next_Month_Status"
    )

# Prediction page
elif page == "Predict Attendance":

    st.header("Predict Student Attendance Risk")

    st.write("Enter the student's details below.")

    col1, col2 = st.columns(2)

    with col1:
        current_attendance = st.slider(
            "Current Attendance (%)", 0, 100, 75
        )

        previous_attendance = st.slider(
            "Previous Attendance (%)", 0, 100, 75
        )

        absences = st.number_input(
            "Absences Last Month", 0, 31, 5
        )

        study_hours = st.slider(
            "Daily Study Hours", 0.5, 12.0, 3.0, 0.5
        )

    with col2:
        assignment_score = st.slider(
            "Assignment Score", 0, 100, 70
        )

        previous_marks = st.slider(
            "Previous Semester Marks", 0, 100, 70
        )

        internal_marks = st.slider(
            "Internal Marks", 0, 100, 70
        )

    if st.button("Predict Attendance Risk"):

        input_data = pd.DataFrame([{
            "Current_Attendance": current_attendance,
            "Previous_Attendance": previous_attendance,
            "Absences_Last_Month": absences,
            "Study_Hours": study_hours,
            "Assignment_Score": assignment_score,
            "Previous_Semester_Marks": previous_marks,
            "Internal_Marks": internal_marks
        }])

        prediction = model.predict(input_data)[0]

        st.subheader("Prediction Result")

        if prediction == "Safe":
            st.success("Student is predicted to be SAFE.")
        else:
            st.error("Student is predicted to be AT RISK.")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            classes = model.classes_

            risk_probability = probabilities[
                list(classes).index("At Risk")
            ]

            st.write(
                f"Estimated At Risk probability: "
                f"{risk_probability * 100:.2f}%"
            )

# Dataset page
elif page == "Student Dataset":

    st.header("Student Records")

    st.dataframe(df, use_container_width=True)

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Student Dataset",
        data=csv,
        file_name="student_attendance.csv",
        mime="text/csv"
    )

# About page
elif page == "About Project":

    st.header("About This Project")

    st.write("""
    This project uses Machine Learning to classify students
    according to their predicted next-month attendance risk.

    Algorithms compared:
    - Logistic Regression
    - Decision Tree
    - Random Forest

    Technologies:
    - Python
    - Pandas
    - Scikit-learn
    - Streamlit
    """)

    st.warning(
        "This project uses synthetic sample data. "
        "Predictions are educational demonstrations, "
        "not validated forecasts of real student attendance."
    )
