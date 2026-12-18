import streamlit as st
import joblib
import pandas as pd

# 1. Muat model yang sudah disimpan
model = joblib.load("model_terbaik.pkl")

# 2. Judul aplikasi
st.title("Prediksi Risiko Diabetes")
st.write("Masukkan data pasien, lalu klik tombol Prediksi.")

# 3. Form input (urutan sama persis dengan saat training)
pregnancies = st.number_input("Jumlah Kehamilan", min_value=0, max_value=20, value=1)
glucose = st.number_input("Glukosa", min_value=1.0, max_value=300.0, value=120.0)
blood_pressure = st.number_input("Tekanan Darah", min_value=1.0, max_value=200.0, value=70.0)
skin_thickness = st.number_input("Ketebalan Kulit", min_value=1.0, max_value=100.0, value=25.0)
insulin = st.number_input("Insulin", min_value=1.0, max_value=900.0, value=100.0)
bmi = st.number_input("BMI", min_value=1.0, max_value=70.0, value=28.0)
pedigree = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.4)
age = st.number_input("Usia", min_value=1, max_value=100, value=30)

# 4. Tombol prediksi
if st.button("Prediksi"):
    data_baru = pd.DataFrame(
        [[pregnancies, glucose, blood_pressure, skin_thickness,
          insulin, bmi, pedigree, age]],
        columns=["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                 "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"])

    prediksi = model.predict(data_baru)[0]
    probabilitas = model.predict_proba(data_baru)[0][1]

    if prediksi == 1:
        st.error(f"Risiko TINGGI diabetes (probabilitas: {probabilitas:.1%})")
    else:
        st.success(f"Risiko RENDAH diabetes (probabilitas: {probabilitas:.1%})")