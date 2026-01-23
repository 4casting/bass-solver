import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import minimize
import plotly.graph_objects as go

# --- SEITEN KONFIGURATION ---
st.set_page_config(page_title="Bass Model Solver & Simulation", layout="wide")

st.title("📊 Synthetisches Bass-Modell: Solver & Simulation")
st.markdown("""
Dieses Tool dient der **Kalibrierung und Simulation** von Diffusionsparametern für B2B-Markteintrittsstrategien.
Es basiert auf dem erweiterten Bass-Modell mit Retention-Komponente.
""")

# --- GLOSSAR & METHODIK (EXPANDER) ---
with st.expander("ℹ️  Methodik, Formel und Glossar anzeigen"):
    st.markdown("""
    ### 1. Das Modell
    Das Modell nutzt die **Synthesized Discrete Growth Formula**, um wiederkehrende Umsätze und Churn abzubilden.
    """)
    
    st.latex(r"""
    N(t) = \underbrace{N(t-1) \cdot (1 - C)}_{\text{Retention Component}} + \underbrace{\left( p + q \cdot \frac{N(t-1)}{M} \right) \cdot (M - N(t-1))}_{\text{Acquisition Component}}
    """)
    
    st.markdown("""
    ### 2. Parameter-Definitionen
    * **$N(t)$:** Aktive Kundenbasis am Ende der Periode $t$.
    * **$M$ (Marktpotenzial):** Maximale Anzahl möglicher Kunden (Serviceable Obtainable Market).
    * **$C$ (Churn Rate):** Prozentsatz der Bestandskunden, die pro Periode abwandern.
    * **$p$ (Innovation):** Koeffizient für externe Einflüsse (Werbung/Initialkäufe).
    * **$q$ (Imitation):** Koeffizient für interne Einflüsse (Mundpropaganda/Viralität).
    
    ### 3. Statistische Metriken
    * **RMSE (Root Mean Squared Error):** Maß für die durchschnittliche Abweichung des Modells von den historischen Daten.
    * **95% CI (Confidence Interval):** Prognose-Korridor, basierend auf der Varianz der historischen Fehler.
    """)

st.markdown("---")

# ==============================================================================
# 1. SETUP & PARAMETER (SIDEBAR)
# ==============================================================================
st.sidebar.header("1. Globale Parameter")

M = st.sidebar.number_input(
    "Marktpotenzial (M)", 
    min_value=100.0, 
    value=100000.0, 
    step=1000.0,
    help="Obergrenze des Marktes (Sättigung)."
)

C = st.sidebar.number_input(
    "Churn Rate (C)", 
    min_value=0.0, 
    max_value=1.0, 
    value=0.10, 
    step=0.01,
    format="%.2f",
    help="Abwanderungsquote pro Periode (z.B. 0.10 = 10%)."
)

N0 = st.sidebar.number_input(
    "Startwert (N0)", 
    min_value=0.0, 
    value=0.0,
    help="Kundenbasis vor t=1 (meistens 0)."
)

forecast_years = st.sidebar.slider(
    "Prognose-Zeitraum (Jahre)", 
    1, 20, 10,
    help="Anzahl der Jahre, die in die Zukunft projiziert werden."
)

# ==============================================================================
# 2. DATENEINGABE (MAIN PAGE)
# ==============================================================================
st.header("2. Historische Daten (Kalibrierung)")
st.markdown("""
**Anleitung:** Kopiere deine Verkaufszahlen (Active Base) aus Excel und füge sie in die Spalte **'Kundenanzahl (Ist)'** ein (`Strg+V`). 
Die Perioden werden automatisch nummeriert, falls du nur eine Spalte einfügst.
""")

# Initialer DataFrame
if 'df_input' not in st.session_state:
    st.session_state.df_input = pd.DataFrame([{"Periode": 1, "Kundenanzahl (Ist)": 0}])

# Dateneditor mit Dynamic Rows für Excel-Paste
edited_df = st.data_editor(
    st.session_state.df_input, 
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    column_config={
        "Periode": st.column_config.NumberColumn(format="%d", step=1),
        "Kundenanzahl (Ist)": st.column_config.NumberColumn(min_value=0, format="%d")
    },
    key="editor"
)

# --- LOGIK: DATEN BEREINIGEN ---
# Leere Zeilen entfernen
df_clean = edited_df.dropna(how='all')

# Automatische Nummerierung der Perioden, falls der User nur Zahlen pastet
if not df_clean.empty:
    # Wir prüfen, ob "Periode" sinnvolle Werte hat, sonst überschreiben wir sie
    # (Einfacher Hack: Wir setzen den Index immer neu auf 1..N)
    df_clean = df_clean.sort_values("Periode").reset_index(drop=True)
    df_clean["Periode"] = range(1, len(df_clean) + 1)

actual_sales = df_clean["Kundenanzahl (Ist)"].values
periods = df_clean["Periode"].values

# ==============================================================================
# 3. SOLVER LOGIK & FUNKTIONEN
# ==============================================================================

def bass_recursive_step(n_prev, p, q, M, C):
    """
    Berechnet N(t) basierend auf N(t-1) gemäß Synthesized Bass Model.
    """
    retention = n_prev * (1 - C)
    market_penetration = n_prev / M
    adoption_rate = p + (q * market_penetration)
    remaining_market = M - n_prev
    
    new_customers = adoption_rate * remaining_market
    
    # Constraints: Nicht negativ, nicht über M
    if new_customers < 0: new_customers = 0
    
    return retention + new_customers

def objective_function(params, actual_data, M, C, n_start):
    """
    Zielfunktion für den Solver (Minimierung der Fehlerquadrate SSE).
    """
    p, q = params
    error = 0
    current_n = n_start
    
    for actual in actual_data:
        predicted_n = bass_recursive_step(current_n, p, q, M, C)
        error += (actual - predicted_n) ** 2
        current_n = predicted_n 
        
    return error

# ==============================================================================
# 4. SOLVER AUSFÜHREN & ANALYSE
# ==============================================================================
solve_col1, solve_col2 = st.columns([1, 2])
with solve_col1:
    st.write("###")
    calc_button = st.button("🚀 Parameter berechnen", type="primary", use_container_width=True)

# Platzhalter für Ergebnisse (damit wir sie später für Monte Carlo nutzen können)
if 'p_opt' not in st.session_state: st.session_state.p_opt = 0.03
if 'q_opt' not in st.session_state: st.session_state.q_opt = 0.38

if calc_button:
    if len(actual_sales) < 3:
        st.error("⚠️ Zu wenige Datenpunkte. Bitte gib mindestens 3 Perioden ein.")
    elif np.any(actual_sales > M):
        st.error(f"⚠️ Unlogische Daten: Ein Wert ist größer als das Marktpotenzial M ({M}).")
    else:
        with st.spinner("Solver optimiert Parameter..."):
            # L-BFGS-B Algorithmus mit Bounds (0 bis 1)
            result = minimize(
                objective_function, 
                [0.03, 0.38], # Startwerte
                args=(actual_sales, M, C, N0),
                bounds=[(0.0, 1.0), (0.0, 1.0)],
                method='L-BFGS-B'
            )
            
            if result.success:
                p_opt, q_opt = result.x
                st.session_state.p_opt = p_opt
                st.session_state.q_opt = q_opt
                
                # --- PROGNOSE BERECHNEN ---
                total_periods = int(max(periods) + forecast_years)
                forecast_timeline = range(1, total_periods + 1)
                
                model_values = []
                current_n = N0
                
                for t in forecast_timeline:
                    next_n = bass_recursive_step(current_n, p_opt, q_opt, M, C)
                    model_values.append(next_n)
                    current_n = next_n
                
                df_result = pd.DataFrame({"Periode": list(forecast_timeline), "Modell_Prognose": model_values})
                
                # --- FEHLER-METRIKEN ---
                # Vergleich nur dort, wo wir Ist-Daten haben
                model_at_actuals = df_result.iloc[:len(actual_sales)]["Modell_Prognose"].values
                residuals = actual_sales - model_at_actuals
                rmse = np.sqrt(np.mean(residuals**2))
                std_error = np.std(residuals)
                
                # Konfidenzintervall berechnen
                ci_95 = 1.96 * std_error
                df_result["Lower_Bound"] = (df_result["Modell_Prognose"] - ci_95).clip(lower=0)
                df_result["Upper_Bound"] = (df_result["Modell_Prognose"] + ci_95).clip(upper=M)
                
                # Merge mit Ist-Daten
                df_actual = pd.DataFrame({"Periode": periods, "Ist_Daten": actual_sales})
                df_final = pd.merge(df_result, df_actual, on="Periode", how="left")
                
                # --- DASHBOARD ANZEIGE ---
                st.subheader("3. Analyse Ergebnisse")
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Innovation (p)", f"{p_opt:.5f}")
                col2.metric("Imitation (q)", f"{q_opt:.5f}")
                col3.metric("RMSE (Fehler)", f"± {rmse:.0f}")
                col4.metric("Modell-Fit (SSE)", f"{result.fun:.0f}")
                
                # --- PLOTLY CHART ---
                fig = go.Figure()
                
                # Confidence Band
                fig.add_trace(go.Scatter(x=df_final["Periode"], y=df_final["Lower_Bound"], mode='lines', line=dict(width=0), showlegend=False, hoverinfo='skip'))
                fig.add_trace(go.Scatter(x=df_final["Periode"], y=df_final["Upper_Bound"], mode='lines', line=dict(width=0), fill='tonexty', fillcolor='rgba(0, 100, 255, 0.15)', name='95% Prognose-Intervall', hoverinfo='skip'))
                
                # Modellkurve
                fig.add_trace(go.Scatter(x=df_final["Periode"], y=df_final["Modell_Prognose"], mode='lines', name='Bass Prognose', line=dict(color='#0068c9', width=3)))
                
                # Ist-Daten
                fig.add_trace(go.Scatter(x=df_final["Periode"], y=df_final["Ist_Daten"], mode='markers', name='Ist-Daten', marker=dict(color='#ff2b2b', size=10)))
                
                fig.add_hline(y=M, line_dash="dot", annotation_text=f"Marktpotenzial M ({M:,.0f})")
                
                fig.update_layout(title="Modell-Fit (Active Customers)", xaxis_title="Periode (t)", yaxis_title="Anzahl Kunden N(t)", template="plotly_white", height=500)
                st.plotly_chart(fig, use_container_width=True)
                
            else:
                st.error("Solver konnte keine optimale Lösung finden. Prüfe die Datenkonsistenz.")

st.markdown("---")

# ==============================================================================
# 5. MONTE CARLO SIMULATION
# ==============================================================================
st.header("4. Monte Carlo Simulation (Risiko-Analyse)")
st.markdown("""
Nutze die gefundenen Parameter, um die Unsicherheit der Zukunft zu simulieren (**Forward-Looking Risk Analysis**).
""")

col_mc1, col_mc2, col_mc3 = st.columns(3)
with col_mc1:
    sim_p = st.number_input("Basis p", value=st.session_state.p_opt, format="%.5f")
    vol_p = st.slider("Unsicherheit p (%)", 0, 50, 20)
with col_mc2:
    sim_q = st.number_input("Basis q", value=st.session_state.q_opt, format="%.5f")
    vol_q = st.slider("Unsicherheit q (%)", 0, 50, 20)
with col_mc3:
    sim_c = st.number_input("Basis Churn", value=C, format="%.3f")
    vol_c = st.slider("Unsicherheit Churn (%)", 0, 50, 20)

iterations = st.slider("Anzahl Iterationen", 100, 5000, 1000)

if st.button("🎲 Simulation starten"):
    
    # Zufallswerte generieren (Normalverteilung um Basiswert)
    np.random.seed(42)
    ps = np.random.normal(sim_p, sim_p * (vol_p/100), iterations).clip(0, 1)
    qs = np.random.normal(sim_q, sim_q * (vol_q/100), iterations).clip(0, 1)
    cs = np.random.normal(sim_c, sim_c * (vol_c/100), iterations).clip(0, 1)
    
    # Simulations-Matrix
    sim_periods = range(1, forecast_years + 1)
    sim_matrix = np.zeros((iterations, len(sim_periods)))
    
    # Progress Bar
    prog_bar = st.progress(0)
    
    # Loop
    for i in range(iterations):
        current_n = N0
        # Wir starten die Simulation ab t=1 (Zukunft, oder ab t=0 je nach Definition)
        # Hier vereinfacht: Wir simulieren eine komplett neue Kurve basierend auf Parametern
        # Alternativ könnte man ab dem letzten "Ist-Wert" starten. 
        # Für Strukturvalidierung simulieren wir oft "from scratch".
        
        for idx, t in enumerate(sim_periods):
            next_n = bass_recursive_step(current_n, ps[i], qs[i], M, cs[i])
            sim_matrix[i, idx] = next_n
            current_n = next_n
        
        if i % 100 == 0: prog_bar.progress(i/iterations)
    
    prog_bar.empty()
    
    # Auswertung (Perzentile)
    p05 = np.percentile(sim_matrix, 5, axis=0)
    p50 = np.percentile(sim_matrix, 50, axis=0)
    p95 = np.percentile(sim_matrix, 95, axis=0)
    
    # Plotting Simulation
    fig_sim = go.Figure()
    
    fig_sim.add_trace(go.Scatter(x=list(sim_periods), y=p05, mode='lines', line=dict(width=0), showlegend=False, name='Worst Case'))
    fig_sim.add_trace(go.Scatter(x=list(sim_periods), y=p95, mode='lines', line=dict(width=0), fill='tonexty', fillcolor='rgba(255, 100, 0, 0.2)', name='90% Wahrscheinlichkeits-Korridor'))
    fig_sim.add_trace(go.Scatter(x=list(sim_periods), y=p50, mode='lines', line=dict(color='orange', width=3), name='Median Szenario'))
    
    fig_sim.update_layout(title=f"Monte Carlo Risiko-Analyse (n={iterations})", xaxis_title="Simulierte Jahre", yaxis_title="Kundenanzahl", template="plotly_white")
    st.plotly_chart(fig_sim, use_container_width=True)
    
    # Kennzahlen
    final_mean = np.mean(sim_matrix[:, -1])
    col_res1, col_res2 = st.columns(2)
    col_res1.metric("Erwartungswert (Jahr X)", f"{final_mean:,.0f}")
    col_res2.metric("Risiko-Range (Min-Max 90%)", f"{p05[-1]:,.0f} - {p95[-1]:,.0f}")
