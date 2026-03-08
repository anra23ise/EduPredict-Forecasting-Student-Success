import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

st.set_page_config(page_title="EduPredict Dashboard", layout="wide")
st.title("🎓 EduPredict – Student Performance Dashboard")

# ------------------------------------------
# 1. Load pre-trained model & scaler
# ------------------------------------------

MODEL_FILENAME = "model.pkl"
SCALER_FILENAME = "scaler.pkl"

try:
    # Load model
    with open(MODEL_FILENAME, "rb") as f:
        model_data = pickle.load(f)
    rf_model = model_data['rf_model']
    lr_model = model_data['lr_model']
    features = model_data['features']

    # Load scaler
    with open(SCALER_FILENAME, "rb") as f:
        scaler = pickle.load(f)

    st.success("✅ Pre-trained model and scaler loaded successfully!")

except Exception as e:
    st.error(f"❌ Could not load model/scaler. Make sure '{MODEL_FILENAME}' and '{SCALER_FILENAME}' exist. Error: {e}")
    st.stop()

# ------------------------------------------
# 2. Upload CSV / Excel for EDA
# ------------------------------------------

st.sidebar.header("📂 Upload Student CSV/Excel File")
uploaded_file = st.sidebar.file_uploader("Upload your CSV or Excel", type=["csv", "xlsx"])

if uploaded_file:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)
    st.success("File uploaded successfully!")

    # ------------------------------------------
    # 3. Show dataset info
    # ------------------------------------------
    st.header("📊 Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Dataset Info")
    st.write(df.describe(include='all'))

    st.subheader("Missing Values")
    st.write(df.isnull().sum())

    # ------------------------------------------
    # 4. EDA Visualizations
    # ------------------------------------------
    st.header("📈 Visual Analysis")

    if "Result" in df.columns:
        st.subheader("Pass vs Fail")
        fig, ax = plt.subplots()
        df["Result"].value_counts().plot(kind="bar", ax=ax)
        ax.set_ylabel("Count")
        st.pyplot(fig)

    if "StudyHours" in df.columns:
        st.subheader("Hours Studied Distribution")
        fig, ax = plt.subplots()
        ax.hist(df["StudyHours"], bins=5, edgecolor="black")
        st.pyplot(fig)

    # ------------------------------------------
    # 5. Data Preparation for Prediction
    # ------------------------------------------
    st.header("🛠 Data Preparation")
    if "Gender" in df.columns:
        df['Gender_num'] = df['Gender'].map({'M': 1, 'F': 0})
    else:
        df['Gender_num'] = 0  # default if Gender column missing

    for col in features:
        if col not in df.columns:
            df[col] = 0  # default/missing feature

    st.success(f"Model Features aligned: {features}")

    # ------------------------------------------
    # 6. Predict New Student / Batch Prediction
    # ------------------------------------------
    st.header("🎯 Predict Student Performance")
    st.info("You can enter single student values or upload CSV/Excel for batch prediction")

    # Single student prediction
    st.subheader("Single Student Input")
    user_input = {}
    for feature in features:
        user_input[feature] = st.number_input(f"Enter {feature}", value=0.0)

    if st.button("Predict Single Student"):
        input_df = pd.DataFrame([user_input])
        input_scaled = scaler.transform(input_df)
        pred_rf = rf_model.predict(input_scaled)[0]
        pred_lr = lr_model.predict(input_scaled)[0]
        st.success(f"🌲 Random Forest Prediction: {'Pass' if pred_rf==1 else 'Fail'}")
        st.success(f"📘 Logistic Regression Prediction: {'Pass' if pred_lr==1 else 'Fail'}")

    # Batch prediction from uploaded file
    
    #if st.checkbox("Predict Batch from Uploaded File"):
    #    batch_df = df[features].fillna(0)
    #    batch_scaled = scaler.transform(batch_df)
    #    pred_rf_batch = rf_model.predict(batch_scaled)
    #    pred_lr_batch = lr_model.predict(batch_scaled)

    #    df['Pred_RF'] = ['Pass' if x==1 else 'Fail' for x in pred_rf_batch]
    #    df['Pred_LR'] = ['Pass' if x==1 else 'Fail' for x in pred_lr_batch]

     #   st.subheader("Batch Predictions Preview")
     #   st.dataframe(df.head())

        # Option to download predictions
      #  csv = df.to_csv(index=False).encode('utf-8')
       # st.download_button(
        #    label="📥 Download Predictions CSV",
         #   data=csv,
          #  file_name='student_predictions.csv',
           # mime='text/csv',
        #)

else:
    st.warning("👈 Please upload a CSV or Excel file to begin.")
