import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import minimize
import plotly.graph_objects as go

# --- SEITEN KONFIGURATION ---
st.set_page_config(page_title="Bass Model Solver (Academic)", layout="wide")

st.title("📊 Synthetisches Bass-Modell Solver")
st.markdown("""
Diese Applikation dient der **Schätzung von Diffusionsparametern (p, q)** für neue Produkte im B2B-Umfeld unter Berücksichtigung von Churn (Kundenabwanderung).
Sie nutzt ein **nicht-lineares Optimierungsverfahren**, um das Modell an historische Marktdaten anzupassen.
""")

# --- GLOSSAR & ERKLÄRUNGEN (EXPANDER) ---
with st.expander("ℹ️  Detaillierte Funktionsweise & Glossar anzeigen (WICHTIG!)"):
    st.markdown("""
    ### 1. Das mathematische Modell
    Das Modell erweitert das klassische Bass-Diffusionsmodell (1969) um eine **Retention-Komponente**, um wiederkehrende Geschäftsbeziehungen (SaaS/Abo) abzubilden.
    
    Die zentrale Formel lautet:
    """)
    
    st.latex(r"""
    N(t) = \underbrace{N(t-1) \cdot (1 - C)}_{\text{Bestandskunden (Retention)}} + \underbrace{\left( p + q \cdot \frac{N(t-1)}{M} \right) \cdot (M - N(t-1))}_{\text{Neuakquise (Acquisition)}}
    """)
    
    st.markdown("""
    ### 2. Glossar der Abkürzungen
    
    **Variablen des Modells:**
    * **$N(t)$ (Active Base):** Die Anzahl der aktiven Kunden zum Ende der Periode $t$.
    * **$M$ (Marktpotenzial):** "Serviceable Obtainable Market". Die theoretische Obergrenze an Kunden, die jemals gewonnen werden können.
    * **$C$ (Churn Rate):** Die Abwanderungsquote. Anteil der Kunden aus dem Vorjahr, die den Vertrag kündigen (z.B. $0.10 = 10\%$).
    * **$p$ (Innovationskoeffizient):** Die "Werbewirksamkeit". Beschreibt Käufe, die unabhängig von anderen Kunden getätigt werden (externe Einflüsse).
    * **$q$ (Imitationskoeffizient):** Der "Mundpropaganda-Effekt". Beschreibt Käufe, die durch Interaktion mit bestehenden Kunden entstehen (interne Einflüsse).
    
    **Statistische Gütekriterien (für die Analyse):**
    * **SSE (Sum of Squared Errors):** Die Summe der quadrierten Abweichungen zwischen Modell und Realität. Der Solver versucht, diesen Wert zu minimieren (Zielfunktion).
    * **RMSE (Root Mean Squared Error):** Die Wurzel aus dem mittleren quadratischen Fehler. 
        * *Interpretation:* "Im Durchschnitt liegt die Modellprognose um **RMSE** Kunden daneben."
    * **Std. Error (Standardfehler):** Maß für die Streuung der Residuen (Restfehler). Wird genutzt, um das Konfidenzintervall zu berechnen.
    * **95% Konfidenzintervall (CI):** Ein statistischer "Korridor". Basierend auf den bisherigen Fehlern des Modells werden die zukünftigen Werte mit 95% Wahrscheinlichkeit in diesem Bereich liegen (unter der Annahme normalverteilter Fehler).
    """)

st.markdown("---")

# --- SIDEBAR: INPUT ---
st.sidebar.header("1. Rahmenbedingungen")

M = st.sidebar.number_input(
    "Marktpotenzial (M)", 
    min_value=100.0, 
    value=100000.0, 
    step=1000.0,
    help="Maximal erreichbare Anzahl an Kunden (Sättigungsgrenze)."
)

C = st.sidebar.number_input(
    "Churn Rate (C)", 
    min_value=0.0, 
    max_value=1.0, 
    value=0.10, 
    step=0.01,
    format="%.2f",
    help="Prozentsatz der Kundenabwanderung pro Periode (z.B. 0.15 für 15%)."
)

N0 = st.sidebar.number_input(
    "Startwert (N0)", 
    min_value=0.0, 
    value=0.0,
    help="Anzahl der Kunden VOR Beginn der Datenerfassung (meistens 0)."
)

forecast_years = st.sidebar.slider(
    "Prognose-Zeitraum (Jahre)", 
    1, 20, 10,
    help="Wie viele Jahre in die Zukunft soll das Modell rechnen?"
)

# --- HAUPTBEREICH: DATENEINGABE ---
st.header("2. Historische Daten eingeben")
st.info("Trage hier die bekannten Jahreswerte (Active Customers) ein. Der Solver nutzt diese Punkte, um die Kurve zu kalibrieren.")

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
        "Periode": st.column_config.NumberColumn(format="%d", step=1, help="Jahr oder Periode (t)"),
        "Kundenanzahl (Ist)": st.column_config.NumberColumn(min_value=0, format="%d", help="Tatsächliche Anzahl aktiver Kunden")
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
        error += (actual - predicted_n) ** 2 # SSE Berechnung
        current_n = predicted_n 
    return error

# --- SOLVER ---
solve_col1, solve_col2 = st.columns([1, 2])
with solve_col1:
    st.write("###")
    calc_button = st.button("🚀 Parameter berechnen & Analysieren", type="primary", help="Startet den L-BFGS-B Algorithmus zur Parameterfindung.")

if calc_button:
    if len(actual_sales) < 3:
        st.error("⚠️ Zu wenige Datenpunkte. Für eine valide Regression werden mindestens 3 Perioden benötigt.")
    elif np.any(actual_sales > M):
        st.error(f"⚠️ Logikfehler: Einer deiner Datenpunkte ist größer als das Marktpotenzial M ({M}).")
    else:
        with st.spinner("Solver optimiert Parameter..."):
            initial_guess = [0.03, 0.38]
            bounds = [(0.0, 1.0), (0.0, 1.0)]
            
            # Optimierung
            result = minimize(
                objective_function, 
                initial_guess, 
                args=(actual_sales, M, C, N0),
                bounds=bounds,
                method='L-BFGS-B'
            )
            
            if result.success:
                p_opt, q_opt = result.x
                
                # Prognose berechnen
                total_periods = int(max(periods) + forecast_years)
                forecast_timeline = range(1, total_periods + 1)
                
                model_values = []
                current_n = N0
                
                for t in forecast_timeline:
                    next_n = bass_recursive_step(current_n, p_opt, q_opt, M, C)
                    model_values.append(next_n)
                    current_n = next_n
                
                df_result = pd.DataFrame({
                    "Periode": list(forecast_timeline),
                    "Modell_Prognose": model_values
                })
                
                # Fehlerstatistiken berechnen
                model_at_actuals = df_result[df_result["Periode"].isin(periods)]["Modell_Prognose"].values
                
                # Validierung
                if len(model_at_actuals) == len(actual_sales):
                    residuals = actual_sales - model_at_actuals
                    sse = np.sum(residuals**2)
                    mse = sse / len(actual_sales)
                    rmse = np.sqrt(mse)
                    std_error = np.std(residuals)
                else:
                    rmse = 0
                    std_error = 0
                
                # Konfidenzintervall
                confidence_interval = 1.96 * std_error
                df_result["Lower_Bound"] = (df_result["Modell_Prognose"] - confidence_interval).clip(lower=0)
                df_result["Upper_Bound"] = (df_result["Modell_Prognose"] + confidence_interval).clip(upper=M)

                # Daten Merge
                df_actual = pd.DataFrame({"Periode": periods, "Ist_Daten": actual_sales})
                df_final = pd.merge(df_result, df_actual, on="Periode", how="left")
                
                # --- ERGEBNIS-DASHBOARD ---
                st.subheader("3. Analyse-Ergebnisse")
                
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Innovation (p)", f"{p_opt:.5f}", help="Startgeschwindigkeit der Kurve")
                col2.metric("Imitation (q)", f"{q_opt:.5f}", help="Steilheit des Wachstums (Viralität)")
                col3.metric("RMSE (Fehler)", f"{rmse:.1f}", help="Root Mean Squared Error: Durchschnittliche Abweichung der Modellwerte von den echten Werten.")
                col4.metric("Modell-Fit (SSE)", f"{result.fun:.0f}", help="Sum of Squared Errors: Die Größe, die der Solver minimiert hat.")

                # --- GRAPH ---
                fig = go.Figure()
                
                # Konfidenzband
                fig.add_trace(go.Scatter(
                    x=df_final["Periode"], y=df_final["Lower_Bound"],
                    mode='lines', line=dict(width=0), showlegend=False, hoverinfo='skip'
                ))
                fig.add_trace(go.Scatter(
                    x=df_final["Periode"], y=df_final["Upper_Bound"],
                    mode='lines', line=dict(width=0),
                    fill='tonexty', fillcolor='rgba(0, 100, 255, 0.15)',
                    name='95% Konfidenzintervall',
                    hoverinfo='skip'
                ))
                
                # Modellkurve
                fig.add_trace(go.Scatter(
                    x=df_final["Periode"], y=df_final["Modell_Prognose"],
                    mode='lines', name='Bass Modell (Prognose)',
                    line=dict(color='#0068c9', width=3)
                ))
                
                # Ist-Daten
                fig.add_trace(go.Scatter(
                    x=df_final["Periode"], y=df_final["Ist_Daten"],
                    mode='markers', name='Historische Daten (Input)',
                    marker=dict(color='#ff2b2b', size=10, symbol='circle')
                ))
                
                fig.add_hline(y=M, line_dash="dot", annotation_text=f"Marktpotenzial M ({M:,.0f})", annotation_position="top left")
                
                fig.update_layout(
                    title="Modell-Fit und Prognose mit Unsicherheitskorridor",
                    xaxis_title="Periode (Jahre)",
                    yaxis_title="Anzahl aktiver Kunden N(t)",
                    template="plotly_white",
                    hovermode="x unified",
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # --- DOWNLOAD ---
                st.subheader("4. Daten-Export")
                st.markdown("Lade die berechneten Daten herunter, um sie in Excel weiterzuverarbeiten.")
                
                csv = df_final.to_csv(index=False, sep=";", decimal=",").encode('utf-8')
                st.download_button(
                    label="📥 CSV herunterladen (Excel-Format)",
                    data=csv,
                    file_name="bass_prognose_export.csv",
                    mime="text/csv"
                )

            else:
                st.error("Der Solver konnte keine optimale Lösung finden. Bitte prüfe, ob die Daten dem typischen S-Kurven-Verlauf widersprechen oder ob M zu klein gewählt wurde.")
