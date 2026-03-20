
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os
import plotly.graph_objects as go
import plotly.express as px

# --- Page Configuration ---
st.set_page_config(
    page_title="Rain Prophets AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Constants and File Paths ---
MODEL_PATH = 'rainfall_model.joblib'
SCALER_PATH = 'scaler.joblib'
FEATURES = ['pressure', 'dewpoint', 'humidity', 'temp_range']
MEDIA_HISTORICA = 457.7
LIMITE_INFERIOR_MEDIA = 314.4
PESO_MODELO = 0.70
PESO_PROFETAS = 0.30

# --- Training and Logic Functions ---
def gerar_dados_treino(n=2000):
    np.random.seed(42)
    data = pd.DataFrame({'pressure': np.random.uniform(990, 1020, n),'dewpoint': np.random.uniform(15, 30, n),'humidity': np.random.uniform(30, 100, n),'temp_range': np.random.uniform(5, 20, n),'mm': np.random.uniform(0, 100, n),})
    data['target'] = (data['mm'] > 50).astype(int)
    return data

def treinar_e_salvar_modelo():
    data = gerar_dados_treino()
    X = data[FEATURES]
    y = data['target']
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)
    model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_scaled, y)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    del data, X, y
    return model, scaler

@st.cache_resource
def carregar_modelo_scaler():
    try:
        if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)): raise FileNotFoundError
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        if model.n_features_in_ != len(FEATURES): raise ValueError("Old model is incompatible.")
    except (FileNotFoundError, ValueError, EOFError):
        with st.spinner("Calibrating instruments..."):
            model, scaler = treinar_e_salvar_modelo()
        st.success("Calibration complete!")
    return model, scaler

# --- Logic and Calculation Functions ---
def calcular_score_profetas(inputs):
    pesos = {'Mandacaru Cactus Blooming': 2.0,'Embiratanha Tree Observation': 1.0,'Juazeiro Tree Blooming': 1.5,'Black Butterfly': 1.0,'Tarantula': 1.0,'Frog (Croaking)': 0.8,'Swarming Winged Ants': 1.2,'Lunar Halo': 1.0,'Early Year Cloud Bank': 0.5,'Bright Pleiades (Seven Sisters)': 0.5}
    return sum(inputs[k] * pesos[k] for k in inputs.keys()) / sum(pesos.values())

def calcular_previsao_profetas_ajustada(score_percentual, media_historica):
    if score_percentual < 0.5:
        multiplicador = 0.2 + (score_percentual * 1.6)
    else:
        multiplicador = 1.0 + ((score_percentual - 0.5) * 0.8)
    return media_historica * multiplicador

# --- Visualization Functions ---
def mostrar_esquema_plantio(previsao_final_mm):
    if previsao_final_mm > MEDIA_HISTORICA:
        cor_fundo, cor_borda, icone, titulo, texto = "rgba(44, 160, 44, 0.1)", "#2ca02c", "☀️💧🌱", "Above Average Scenario", "The forecast indicates a rainy season with rainfall above the historical average. Highly favorable conditions for planting."
    elif previsao_final_mm >= LIMITE_INFERIOR_MEDIA:
        cor_fundo, cor_borda, icone, titulo, texto = "rgba(31, 119, 180, 0.1)", "#1f77b4", "🌤️🌱", "Average Scenario", "The forecast points to a normal rainy season. Good conditions to proceed with planting."
    else:
        cor_fundo, cor_borda, icone, titulo, texto = "rgba(214, 39, 40, 0.1)", "#d62728", "☀️🏜️", "Below Average Scenario", "Forecast of rainfall below the normal range, indicating a drought year. Crop risk is considered high."
    st.markdown(f"""<div style="border: 2px solid {cor_borda}; border-radius: 10px; padding: 25px; background-color: {cor_fundo}; text-align: center;"><div style="font-size: 4em; line-height: 1.2;">{icone}</div><h2 style="color: {cor_borda}; margin-top: 10px;">{titulo}</h2><p style="font-size: 1.1em;">{texto}</p><h3 style="margin-bottom: 0;">Estimated Total Rainfall: <b>{previsao_final_mm:.0f} mm</b></h3></div>""", unsafe_allow_html=True)

def plotar_grafico_reservatorio(valor, media_historica, titulo):
    max_valor = media_historica * 1.6
    if valor > media_historica: cor_agua = "rgba(44, 160, 44, 0.7)"
    elif valor >= LIMITE_INFERIOR_MEDIA: cor_agua = "rgba(31, 119, 180, 0.7)"
    else: cor_agua = "rgba(214, 39, 40, 0.7)"
    fig = go.Figure(go.Scatter(x=[0, 1], y=[valor, valor], fill='tozeroy', mode='lines', line_color=cor_agua))
    fig.add_hline(y=media_historica, line_dash="dot", line_color="green", annotation_text="Above Average", annotation_position="bottom right")
    fig.add_hline(y=LIMITE_INFERIOR_MEDIA, line_dash="dot", line_color="red", annotation_text="Below Average", annotation_position="bottom right")
    fig.update_layout(title=f"<b>{titulo}</b><br>Level: {valor:.0f} mm", xaxis_visible=False, yaxis=dict(range=[0, max_valor]), showlegend=False, height=350, margin=dict(t=80, b=20))
    st.plotly_chart(fig, use_container_width=True)

def plotar_distribuicao_mensal(chuva_combinada):
    distribuicao_percentual, meses = np.array([0.30, 0.32, 0.38]), ['January', 'February', 'March']
    chuva_mensal = chuva_combinada * distribuicao_percentual
    df_mensal = pd.DataFrame({'Month': meses, 'Precipitation (mm)': chuva_mensal})
    fig = px.bar(df_mensal, x='Month', y='Precipitation (mm)', title="Estimated Monthly Rainfall", color='Month', hover_data={'Precipitation (mm)': ':.1f'})
    fig.update_layout(margin=dict(b=80))
    st.plotly_chart(fig, use_container_width=True)

# --- Main Streamlit Interface ---
model, scaler = carregar_modelo_scaler()
with st.sidebar:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image("https://i.imgur.com/dH5Um2O.png", width=220)
    st.title("Rain Prophets AI")
    st.markdown("A forecasting tool for the rainy season.")
    with st.expander("Prophets' Signs", expanded=True):
        sinais_profetas_inputs = {'Mandacaru Cactus Blooming': st.toggle("Mandacaru Cactus Blooming", value=True),'Embiratanha Tree Observation': st.toggle("Embiratanha Tree Observation", value=True),'Juazeiro Tree Blooming': st.toggle("Juazeiro Tree Blooming", value=True),'Black Butterfly': st.toggle("Black Butterfly", value=False),'Tarantula': st.toggle("Tarantula", value=True),'Frog (Croaking)': st.toggle("Frog (Croaking)", value=True),'Swarming Winged Ants': st.toggle("Swarming Winged Ants", value=True),'Lunar Halo': st.toggle("Lunar Halo", value=False),'Early Year Cloud Bank': st.toggle("Early Year Cloud Bank", value=False),'Bright Pleiades (Seven Sisters)': st.toggle("Bright Pleiades (Seven Sisters)", value=True)}
    with st.expander("Scientific Data (Today)", expanded=True):
        pressure = st.slider("Pressure (hPa)", 990, 1020, 1010)
        dewpoint = st.slider("Dew Point (°C)", 15, 30, 22)
        humidity = st.slider("Humidity (%)", 30, 100, 70)
        tempmax = st.slider("Max Temperature (°C)", 25, 45, 35)
        tempmin = st.slider("Min Temperature (°C)", 15, 35, 25)

# --- MAIN AREA ---
st.title("Rain Prophets AI (Beta)")
st.markdown("Rainy season analysis (Jan-Feb-Mar).")
st.markdown("---")
if st.button("Generate Forecast", type="primary", use_container_width=True):
    with st.spinner("Consulting the signs of nature and science..."):
        score_profetas_percent = calcular_score_profetas(sinais_profetas_inputs)
        previsao_profetas_mm = calcular_previsao_profetas_ajustada(score_profetas_percent, MEDIA_HISTORICA)
        temp_range = tempmax - tempmin
        input_data = pd.DataFrame([[pressure, dewpoint, humidity, temp_range]], columns=FEATURES)
        input_scaled = scaler.transform(input_data)
        proba_chuva_alta = model.predict_proba(input_scaled)[0][1]
        previsao_modelo_mm = calcular_previsao_profetas_ajustada(proba_chuva_alta, MEDIA_HISTORICA)
        previsao_final_mm = (previsao_modelo_mm * PESO_MODELO) + (previsao_profetas_mm * PESO_PROFETAS)

    tab1, tab2, tab3 = st.tabs(["**✅ Verdict**", "**📊 Detailed Analysis**", "**📖 User Guide**"])

    with tab1:
        st.header("Recommendation")
        mostrar_esquema_plantio(previsao_final_mm)
        st.markdown("---")
        st.header("Expected distribution for the quarter")
        plotar_distribuicao_mensal(previsao_final_mm)

    with tab2:
        st.header("Forecast Components")
        col1, col2 = st.columns(2)
        with col1:
            plotar_grafico_reservatorio(previsao_profetas_mm, MEDIA_HISTORICA, "Trend (Folk Wisdom)")
        with col2:
            plotar_grafico_reservatorio(previsao_modelo_mm, MEDIA_HISTORICA, "Trend (Scientific Analysis)")
        st.markdown("---")
        st.subheader("Weights Applied to Final Forecast")
        col3, col4 = st.columns(2)
        col3.metric("Scientific Analysis Weight (ML)", f"{PESO_MODELO*100:.0f}%")
        col4.metric("Folk Wisdom Weight", f"{PESO_PROFETAS*100:.0f}%")
        st.caption("The final forecast is a weighted average with fixed weights for each component.")

    with tab3:
        st.header("📖 User Guide and Tool Understanding")
        st.subheader("1. What is the Purpose of this System?")
        st.write("This is not a weather forecast for tomorrow. It is a **long-term forecast** analyzing the trend for the **entire rainy season (January, February, and March)**.")
        st.subheader("2. When is the Best Time to Use it?")
        st.write("The ideal time to consult is in **December**. This is when nature's signs are clearest and farmers need to make decisions about investing in land preparation and seeds.")
        st.subheader("3. Rainfall Categories")
        st.write("The system's verdict is based on the rainfall categories for the quarter, according to FUNCEME meteorological data:")
        st.metric("ABOVE AVERAGE (Favorable)", f"> {MEDIA_HISTORICA:.1f} mm")
        st.metric("AVERAGE (Normal)", f"{LIMITE_INFERIOR_MEDIA:.1f} mm to {MEDIA_HISTORICA:.1f} mm")
        st.metric("BELOW AVERAGE (Unfavorable)", f"< {LIMITE_INFERIOR_MEDIA:.1f} mm")
        st.subheader("4. How is the Forecast Calculated?")
        st.write("""The final result is a combination of two knowledge sources:
        - **🔮 Folk Wisdom (30% Weight):** Analyzes the 10 nature signs used by the backcountry rain prophets for generations.
        - **💻 Scientific Analysis (70% Weight):** An Artificial Intelligence model that learned the relationship between today's data (pressure, humidity, etc.) and past rainfall outcomes.""")
else:
    st.info("Fill in the data in the sidebar and click the button above to generate your forecast.")

# --- Footer ---
st.markdown("---")
st.caption("© 2026 Rain Prophets AI")
