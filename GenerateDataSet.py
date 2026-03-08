import pandas as pd
import numpy as np

# -----------------------------
# Load original dataset
# -----------------------------
file_path = "IAT_Dataset_50_Rows.xlsx"
df = pd.read_excel(file_path)

# -----------------------------
# Function to generate synthetic students
# -----------------------------
def generate_students(df, n_new=500):
    new_rows = []
    for i in range(n_new):
        student_id = df['StudentID'].max() + i + 1
        name = f"Student{student_id}"
        age = np.random.choice(df['Age'])
        gender = np.random.choice(df['Gender'])
        attendance = int(np.clip(np.random.normal(df['Attendance'].mean(), 10), 50, 100))
        cgpa = round(np.clip(np.random.normal(df['CGPA'].mean(), 1), 5, 10), 1)
        study_hours = round(np.clip(np.random.normal(df['StudyHours'].mean(), 1), 1, 5), 1)
        iats = int(np.clip(np.random.normal(df['IATS'].mean(), 10), 40, 90))
        # Probability-based Pass/Fail
        prob_pass = (attendance/100 + cgpa/10 + study_hours/5 + iats/100)/4
        result = 'Pass' if np.random.rand() < prob_pass else 'Fail'
        new_rows.append([student_id, name, age, gender, attendance, cgpa, study_hours, iats, result])
    return pd.DataFrame(new_rows, columns=df.columns)

# -----------------------------
# Generate synthetic students
# -----------------------------
df_new = generate_students(df, n_new=500)

# -----------------------------
# Combine with original dataset
# -----------------------------
df_augmented = pd.concat([df, df_new], ignore_index=True)

# Shuffle dataset
df_augmented = df_augmented.sample(frac=1, random_state=42).reset_index(drop=True)

# -----------------------------
# Save back to same Excel file
# -----------------------------
df_augmented.to_excel(file_path, index=False)

print("Augmented dataset saved!")
print("New dataset shape:", df_augmented.shape)
print(df_augmented.head())
