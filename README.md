# EduPredict: Student Success Forecasting
📌 Project Overview
EduPredict is a machine learning-based system designed to forecast student academic success. By analyzing internal assessment data and student patterns, the project provides early predictions to help educators intervene and support students effectively.

📂 Repository Structure
EduPredictMerged.ipynb: The main Jupyter Notebook containing data preprocessing, exploratory data analysis (EDA), and model training.

GenerateDataSet.py: A script used to programmatically create or augment the student performance dataset.

IAT_Dataset_50_Rows.xlsx: The primary dataset used for training and testing (Internal Assessment Test data).

model.pkl & scaler.pkl: The serialized machine learning model and data scaler for consistent predictions.

PredictDashBoardPKL.py: A Python-based dashboard (likely Streamlit or Dash) to interactively predict student outcomes.

Report/: Contains the detailed documentation and LaTeX source files for the project.

🛠️ Tech Stack
Language: Python

Libraries: Pandas, Scikit-Learn, NumPy

Model: Logistic Regression (as indicated by your Logistic regression.png)

Deployment: Dashboard interface for real-time forecasting.

🚀 Getting Started
Clone the repository:

Bash
git clone https://github.com/YourUsername/EduPredict-Student-Success.git
Install dependencies:

Bash
pip install pandas scikit-learn streamlit
Run the Dashboard:

Bash
python PredictDashBoardPKL.py
📊 Methodology
The project follows a standard Data Science pipeline:

Data Collection: Using Internal Assessment Test (IAT) records.

Preprocessing: Feature scaling using scaler.pkl to normalize student metrics.

Modeling: Training a Logistic Regression classifier to categorize student success.

Evaluation: Visualizing results through confusion matrices and regression plots.
