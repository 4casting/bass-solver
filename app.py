import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import minimize
import plotly.graph_objects as go

# --- SEITEN KONFIGURATION ---
st.set_page_config(page_title="Bass Model Solver (mit Fehlerbereich)", layout="wide")

st.title("📊 Synthetisches Bass-Modell Solver")
st.markdown("Berechnung von **p**, **q** und dem **95% Prognose-Intervall**.")

# Formel anzeigen
st.latex(r"""
N(t) = N(t-1) \cdot (1 - C) + \left( p + q \cdot \frac{N(t-1)}{M} \right) \cdot (M - N(t-1))
""")

st.markdown("---")

# --- SIDEBAR: GLOBALE PARAMETER ---
st.sidebar.header("1. Rahmenbedingungen")

M = st.sidebar.number_input(
    "Marktpotenzial (M)", 
    min_value=100.0, 
    value=100000.0, 
    step=1000.0
)

C = st.sidebar.number_input(
    "Churn Rate (C)", 
    min_value=0.0, 
    max_value=1.0, 
    value=0.10, 
    step=0.01,
    format="%.2f"
)

N0 = st.sidebar.number_input("Startwert (N0)", min_value=0.0, value=0.0)

forecast_years = st.sidebar.slider("Prognose-Zeitraum (Jahre)", 1, 20, 10)

# --- HAUPTBEREICH: DATENEINGABE ---
st.header("2. Historische Daten eingeben")

if 'df_input' not in st.session_state:
    data = {
        "Periode": [1, 2, 3, 4],
        "Kundenanzahl (Ist)": [1500, 3800, 8900, 15500]
    }
    st.session_state.df_input = pd.DataFrame(data)

edited_df = st.data_editor(
    st.session_state.df_input, 
    num_rows="dynamic", 
    hide_index=True,
    column_config={
        "Periode": st.column_config.NumberColumn(format="%d", step=1),
        "Kundenanzahl (Ist)": st.column_config.NumberColumn(min_value=0, format="%d")
    }
)

df_clean = edited_df.sort_values("Periode").dropna()
actual_sales = df_clean["Kundenanzahl (Ist)"].values
periods = df_clean["Periode"].values

# --- LOGIK ---
def bass_recursive_step(n_prev, p, q, M, C):
    retention = n_prev * (1 - C)
    market_penetration = n_prev / M
    adoption_rate = p + (q * market_penetration)
    remaining_market = M - n_prev
    new_customers = adoption_rate * remaining_market
    if new_customers < 0: new_customers = 0
    return retention + new_customers

def objective_function(params, actual_data, M, C, n_start):
    p, q = params
    error = 0
    current_n = n_start
    for actual in actual_data:
        predicted_n = bass_recursive_step(current_n, p, q, M, C)
        error += (actual - predicted_n) ** 2
        current_n = predicted_n 
    return error

# --- SOLVER ---
solve_col1, solve_col2 = st.columns([1, 2])
with solve_col1:
    st.write("###")
    calc_button = st.button("🚀 Parameter berechnen", type="primary")

if calc_button:
    if len(actual_sales) < 3:
        st.error("Zu wenige Datenpunkte (min. 3).")
    elif np.any(actual_sales > M):
        st.error(f"Fehler: Datenpunkt > Marktpotenzial ({M}).")
    else:
        with st.spinner("Optimiere..."):
            initial_guess = [0.03, 0.38]
            bounds = [(0.0, 1.0), (0.0, 1.0)]
            
            result = minimize(
                objective_function, 
                initial_guess, 
                args=(actual_sales, M, C, N0),
                bounds=bounds,
                method='L-BFGS-B'
            )
            
            if result.success:
                p_opt, q_opt = result.x
                
                # --- PROGNOSE & FEHLERBERECHNUNG ---
                total_periods = int(max(periods) + forecast_years)
                forecast_timeline = range(1, total_periods + 1)
                
                model_values = []
                current_n = N0
                
                # 1. Modellwerte berechnen
                for t in forecast_timeline:
                    next_n = bass_recursive_step(current_n, p_opt, q_opt, M, C)
                    model_values.append(next_n)
                    current_n = next_n
                
                df_result = pd.DataFrame({
                    "Periode": list(forecast_timeline),
                    "Modell_Prognose": model_values
                })
                
                # 2. Fehler (Residual Standard Error) berechnen
                # Wir vergleichen nur die Perioden, wo wir echte Daten haben
                model_at_actuals = df_result[df_result["Periode"].isin(periods)]["Modell_Prognose"].values
                
                # Sicherstellen, dass Längen gleich sind (falls Perioden-Lücken existieren)
                if len(model_at_actuals) == len(actual_sales):
                    residuals = actual_sales - model_at_actuals
                    std_error = np.std(residuals) # Standardabweichung der Fehler
                else:
                    std_error = 0 # Fallback
                
                # 3. Konfidenzintervall (95% = 1.96 * Sigma)
                # Wir addieren/subtrahieren den Fehler von der Prognose
                confidence_interval = 1.96 * std_error
                
                df_result["Lower_Bound"] = df_result["Modell_Prognose"] - confidence_interval
                df_result["Upper_Bound"] = df_result["Modell_Prognose"] + confidence_interval
                
                # Bounds dürfen nicht unlogisch sein (<0 oder >M)
                df_result["Lower_Bound"] = df_result["Lower_Bound"].clip(lower=0)
                df_result["Upper_Bound"] = df_result["Upper_Bound"].clip(upper=M)

                # Daten zusammenführen
                df_actual = pd.DataFrame({"Periode": periods, "Ist_Daten": actual_sales})
                df_final = pd.merge(df_result, df_actual, on="Periode", how="left")
                
                # --- METRIKEN ANZEIGEN ---
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Innovation (p)", f"{p_opt:.6f}")
                col2.metric("Imitation (q)", f"{q_opt:.6f}")
                col3.metric("Modell-Fehler (Ø)", f"± {std_error:.0f}")
                col4.metric("RMSE", f"{np.sqrt(result.fun/len(actual_sales)):.0f}")

                # --- PLOTLY CHART (MIT SHADED AREA) ---
                fig = go.Figure()
                
                # 1. Untere Grenze (unsichtbare Linie)
                fig.add_trace(go.Scatter(
                    x=df_final["Periode"], 
                    y=df_final["Lower_Bound"],
                    mode='lines',
                    line=dict(width=0),
                    showlegend=False,
                    name='Lower Bound'
                ))
                
                # 2. Obere Grenze (gefüllt bis zur unteren Grenze)
                fig.add_trace(go.Scatter(
                    x=df_final["Periode"], 
                    y=df_final["Upper_Bound"],
                    mode='lines',
                    line=dict(width=0),
                    fill='tonexty', # Füllt Fläche zur vorherigen Trace (Lower Bound)
                    fillcolor='rgba(0, 100, 255, 0.2)', # Leichtes Blau, transparent
                    name='95% Prognose-Intervall'
                ))
                
                # 3. Haupt-Linie (Prognose)
                fig.add_trace(go.Scatter(
                    x=df_final["Periode"], 
                    y=df_final["Modell_Prognose"],
                    mode='lines',
                    name='Modell Prognose',
                    line=dict(color='blue', width=3)
                ))
                
                # 4. Ist-Daten
                fig.add_trace(go.Scatter(
                    x=df_final["Periode"], 
                    y=df_final["Ist_Daten"],
                    mode='markers',
                    name='Ist-Daten',
                    marker=dict(color='red', size=10)
                ))
                
                fig.add_hline(y=M, line_dash="dot", annotation_text="Marktpotenzial (M)")
                
                fig.update_layout(
                    title="Bass-Modell mit Unsicherheitsbereich (Active Base)",
                    xaxis_title="Periode (t)",
                    yaxis_title="Aktive Kunden",
                    template="plotly_white",
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # --- DOWNLOAD OPTION ---
                csv = df_final.to_csv(index=False).encode('utf-8')
                st.download_button("📥 Prognose-Daten herunterladen (CSV)", csv, "bass_prognose.csv", "text/csv")

            else:
                st.error("Keine Lösung gefunden.")
