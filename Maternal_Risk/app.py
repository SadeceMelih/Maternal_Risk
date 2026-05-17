import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from data_processor import DataProcessor
from model_engine import ModelEngine

# sayfa konf.
st.set_page_config(page_title="Risk Analiz Paneli", layout="wide")

st.title("Anne Sagligi Risk Tahmin Modeli")
st.markdown("Makine ogrenmesi yontemleri ile risk analizi.")

DATA_FILE = "maternal_health_data.csv"

@st.cache_resource
def initialize_system():
    # processor ve model init
    processor = DataProcessor(DATA_FILE)
    X_train, X_test, y_train, y_test = processor.load_and_preprocess()
    
    engine = ModelEngine()
    results = engine.train_and_evaluate(X_train, X_test, y_train, y_test)
    
    return processor, engine, results

try:
    processor, engine, results = initialize_system()
except Exception as e:
    st.error(f"Sistem baslatilamadi: {e}")
    st.stop()

# sidebar inputlari
st.sidebar.header("Hasta Veri Girisi")

def user_input_features():
    anne_yasi = st.sidebar.number_input("Anne Yasi", min_value=10, max_value=80, value=25)
    buyuk_tansiyon = st.sidebar.number_input("Sistolik Tansiyon", min_value=50, max_value=200, value=120)
    kucuk_tansiyon = st.sidebar.number_input("Diyastolik Tansiyon", min_value=30, max_value=150, value=80)
    kan_sekeri = st.sidebar.number_input("Kan Sekeri (BS)", min_value=3.0, max_value=20.0, value=7.0)
    vucut_sicakligi = st.sidebar.number_input("Vucut Sicakligi", min_value=30.0, max_value=45.0, value=36.6)
    kalp_atim = st.sidebar.number_input("Kalp Atim Hizi", min_value=40, max_value=150, value=70)
    
    data = {
        'Anne_Yasi': anne_yasi,
        'Buyuk_Tansiyon': buyuk_tansiyon,
        'Kucuk_Tansiyon': kucuk_tansiyon,
        'Kan_Sekeri': kan_sekeri,
        'Vucut_Sicakligi_C': vucut_sicakligi,
        'Kalp_Atim_Hizi': kalp_atim
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()
selected_model = st.sidebar.selectbox("Model Secimi", list(engine.models.keys()))

# performans gosterimi
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Model Performans Karsilastirmasi")
    scores_df = pd.DataFrame(list(results.items()), columns=['Model', 'Accuracy'])
    scores_df = scores_df.sort_values(by='Accuracy', ascending=False)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x='Accuracy', y='Model', data=scores_df, palette='muted', ax=ax)
    ax.set_xlim(0, 1.0)
    st.pyplot(fig)

with col2:
    best_model_name = scores_df.iloc[0]['Model']
    best_model_score = scores_df.iloc[0]['Accuracy']
    st.metric("En Yuksek Basari", best_model_name, f"{best_model_score*100:.2f}%")

st.divider()

if st.button('Tahmin Yap'):
    processed_input = processor.preprocess_input(input_df)
    prediction_idx = engine.predict_risk(selected_model, processed_input)
    prediction_label = processor.reverse_mapping[prediction_idx]
    
    st.write(f"Tahmin Sonucu ({selected_model}): **{prediction_label}**")
    
    if prediction_idx == 2:
        st.warning("Yuksek risk durumu.")
    elif prediction_idx == 1:
        st.info("Orta risk durumu.")
    else:
        st.success("Dusuk risk durumu.")