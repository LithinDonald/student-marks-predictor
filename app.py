import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import streamlit as st

# -----------------------
# Load dataset
# -----------------------
data = pd.read_csv("student_data.csv")

X = data[["hours", "attendance", "sleep"]]
y = data["marks"]

# -----------------------
# Train model
# -----------------------
model = LinearRegression()
model.fit(X, y)

# -----------------------
# Streamlit UI
# -----------------------
st.title("🎓 Student Marks Predictor")

st.write("Enter details below:")

hours = st.slider("Study Hours", 0, 12, 5)
attendance = st.slider("Attendance (%)", 0, 100, 70)
sleep = st.slider("Sleep Hours", 0, 10, 7)

if st.button("Predict Marks"):
    prediction = model.predict([[hours, attendance, sleep]])
    st.success(f"Predicted Marks: {prediction[0]:.2f}")