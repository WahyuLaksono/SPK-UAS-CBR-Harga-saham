import streamlit as st
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score


st.set_page_config(page_title="SPK Prediksi Saham", layout="wide")
st.title("📈 SPK Prediksi Harga Saham (Classification + CBR)")


DATA_PATH = "data/dataset_final_saham.csv"


# ============================
# LOAD DATASET MASTER
# ============================
if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
else:
    df = pd.DataFrame()

# ============================
# UPLOAD DATASET BARU
# ============================
st.subheader("📂 Upload Dataset Baru")
new_file = st.file_uploader("Upload CSV Dataset Harian", type=["csv"])


if new_file:
    new_data = pd.read_csv(new_file)
    
    if df.empty:
        df = new_data
    else:
        df = pd.concat([df, new_data], ignore_index=True)
        
    df.to_csv(DATA_PATH, index=False)
    st.success("Dataset berhasil diperbarui dan disimpan")

# ============================
# TAMPILKAN DATASET
# ============================
if not df.empty:
    st.subheader("📊 Dataset Master")
    st.dataframe(df)
    
    fitur = [
        "Sebelumnya", "Open Price", "Tertinggi",
        "Terendah", "Penutupan", "Volume",
        "Nilai", "Frekuensi"
    ]
    
    X = df[fitur]
    y = df["Target"]

    # ============================
    # CLASSIFICATION
    # ============================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    acc = accuracy_score(y_test, clf.predict(X_test))
    st.success(f"🎯 Akurasi Model: {acc:.2f}")

    # ============================
    # CBR - KNN
    # ============================
    knn = NearestNeighbors(n_neighbors=3)
    knn.fit(X)
    
    
    st.subheader("🔮 Prediksi Saham Baru")
    
    input_data = []
    for col in fitur:
        val = st.number_input(col)
        input_data.append(val)

    if st.button("Prediksi & Cari Kasus Mirip"):
        input_df = pd.DataFrame([input_data], columns=fitur)
        
        # Classification
        class_result = clf.predict(input_df)[0]
        
        # CBR
        distances, indices = knn.kneighbors(input_df)
        similar_cases = df.iloc[indices[0]]
        
        st.subheader("📌 Kasus Saham Paling Mirip (CBR)")
        st.dataframe(similar_cases)
        
        if class_result == 1:
            st.success("📈 Keputusan: BUY")
            
        else:
            st.error("📉 Keputusan: SELL")