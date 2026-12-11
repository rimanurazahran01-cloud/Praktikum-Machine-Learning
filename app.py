import streamlit as st, pandas as pd, joblib

model = joblib.load('model_churn.pkl')
st.title("Prediksi Pelanggan Churn (Telco)")
st.write("Isi data pelanggan, lalu klik Prediksi.")

senior = st.selectbox("Pelanggan lansia (Senior Citizen)?", [0, 1], format_func=lambda x: "Ya" if x == 1 else "Tidak")
tenure = st.slider("Lama berlangganan (bulan)", 0, 72, 12)
monthly = st.number_input("Biaya bulanan", 18.0, 120.0, 70.0)
contract = st.selectbox("Kontrak", ["Month-to-month", "One year", "Two year"])
internet = st.selectbox("Layanan internet", ["DSL", "Fiber optic", "No"])
payment = st.selectbox("Metode pembayaran", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
tech = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
paperless = st.selectbox("Paperless billing", ["Yes", "No"])

if st.button("Prediksi"):
    data = pd.DataFrame([{
        'SeniorCitizen': senior, 'tenure': tenure, 'MonthlyCharges': monthly,
        'TotalCharges': tenure * monthly,
        'BaruDaftar': int(tenure <= 12),
        'Contract': contract, 'InternetService': internet,
        'PaymentMethod': payment, 'TechSupport': tech, 'PaperlessBilling': paperless}])
    prob = model.predict_proba(data)[0][1]
    if prob >= 0.5:
        st.error(f"Pelanggan berisiko CHURN (peluang {prob:.0%})")
    else:
        st.success(f"Pelanggan kemungkinan BERTAHAN (peluang churn {prob:.0%})")