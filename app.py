import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import minimize
import plotly.graph_objects as go

# --- SEITEN KONFIGURATION ---
st.set_page_config(page_title="Bass Model: Solver & Simulation Unified", layout="wide")

st.title("📊 Synthetisches Bass-Modell: Analyse & Prognose")
st.markdown("""
Dieses Tool kombiniert **Parameter-Schätzung (Solver)** mit **Risiko-Analyse (Monte Carlo)** in einer Ansicht.
""")

# --- GLOSSAR & METHODIK ---
with st.expander("ℹ️  Erklärung der Metriken & Formel"):
    st.markdown("""
    **Das Modell (Synthesized Bass with Churn):**
    """)
    st.latex(r"""N(t) = N(t-1) \cdot (1 - C) + \left( p + q \cdot \frac{N(t-1)}{M} \right) \cdot (M - N(t-1))""")
    st.markdown("""
    **Abkürzungen:**
    * **RMSE (Root Mean Squared Error):** Die durchschnittliche Abweichung der Modell-Linie von deinen echten Datenpunkten. Je niedriger, desto besser der Fit.
    * **p (Innovation):** Externe Käufe (Werbung).
    * **q (Imitation):** Interne Käufe (Viralität/Mundpropaganda).
    * **MCS (Monte Carlo Simulation):** Wir berechnen 1.000 mögliche Zukünfte basierend auf Parameter-Schwankungen. Der farbige Bereich zeigt, wo 90% der Ergebnisse landen.
    """)

st.markdown("---")

# ==============================================================================
# 1. SETUP & PARAMETER (SIDEBAR)
# ==============================================================================
st.sidebar.header("1. Globale Parameter")

M = st.sidebar.number_input(
    "Marktpotenzial (M)", 
    min_value=100.0, value=100000.0, step=1000.0,
    help="Obergrenze des Marktes."
)

C = st.sidebar.number_input(
    "Churn Rate (C)", 
    min_value=0.0, max_value=1.0, value=0.10, step=0.01, format="%.2f",
    help="Abwanderungsquote pro Periode."
)

N0 = st.sidebar.number_input("Startwert (N0)", value=0.0)

forecast_years = st.sidebar.slider("Prognose-Zeitraum (Jahre)", 1, 20, 10)

# ==============================================================================
# 2. DATENEINGABE
# ==============================================================================
st.header("2. Historische Daten (Input)")
st.markdown("Kopiere deine Daten aus Excel und füge sie unten ein (`Strg+V` in die erste Zelle).")

if 'df_input' not in st.session_state:
    st.session_state.df_input = pd.DataFrame([{"Periode": 1, "Kundenanzahl (Ist)": 0}])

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

# Daten reinigen
df_clean = edited_df.dropna(how='all')
if not df_clean.empty:
    df_clean = df_clean.sort_values("Periode").reset_index(drop=True)
    df_clean["Periode"] = range(1, len(df_clean) + 1) # Auto-Numbering

actual_sales = df_clean["Kundenanzahl (Ist)"].values
periods = df_clean["Periode"].values

# ==============================================================================
# 3. LOGIK: SOLVER & SIMULATION
# ==============================================================================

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

# State Management für Ergebnisse
if 'solver_result' not in st.session_state:
    st.session_state.solver_result = None

# Button zum Starten des Solvers
if st.button("🚀 Modell berechnen", type="primary"):
    if len(actual_sales) < 3:
        st.error("Bitte mindestens 3 Datenpunkte eingeben.")
    elif np.any(actual_sales > M):
        st.error(f"Datenpunkt größer als Marktpotenzial M ({M}).")
    else:
        with st.spinner("Optimiere Parameter..."):
            result = minimize(
                objective_function, [0.03, 0.38], args=(actual_sales, M, C, N0),
                bounds=[(0.0, 1.0), (0.0, 1.0)], method='L-BFGS-B'
            )
            if result.success:
                st.session_state.solver_result = {
                    'p': result.x[0], 'q': result.x[1], 'sse': result.fun
                }
            else:
                st.error("Keine Lösung gefunden.")

# ==============================================================================
# 4. VISUALISIERUNG (KOMBINIERT)
# ==============================================================================

if st.session_state.solver_result:
    res = st.session_state.solver_result
    p_opt, q_opt = res['p'], res['q']
    
    st.markdown("---")
    st.header("3. Ergebnis & Simulation")
    
    # Metriken anzeigen
    col1, col2, col3 = st.columns(3)
    col1.metric("Innovation (p)", f"{p_opt:.5f}")
    col2.metric("Imitation (q)", f"{q_opt:.5f}")
    
    # RMSE berechnen (nur auf Historie)
    model_check = []
    curr = N0
    for _ in periods:
        nxt = bass_recursive_step(curr, p_opt, q_opt, M, C)
        model_check.append(nxt)
        curr = nxt
    rmse = np.sqrt(np.mean((actual_sales - model_check)**2))
    col3.metric("RMSE (Fehler)", f"± {rmse:.0f}")

    # --- SIMULATIONS EINSTELLUNGEN ---
    with st.expander("⚙️ Einstellungen für Monte-Carlo Simulation (Volatilität)", expanded=True):
        sc1, sc2, sc3 = st.columns(3)
        vol_p = sc1.slider("Unsicherheit p (%)", 0, 50, 20)
        vol_q = sc2.slider("Unsicherheit q (%)", 0, 50, 20)
        vol_c = sc3.slider("Unsicherheit Churn (%)", 0, 50, 20)
        iterations = 1000 # Fixiert für Performance oder auch Slider

    # --- BERECHNUNG: SOLVER KURVE & SIMULATION ---
    # Zeitachse
    total_periods = int(max(periods) + forecast_years)
    timeline = list(range(1, total_periods + 1))
    
    # 1. Deterministische Kurve (Solver Best Fit)
    best_fit_vals = []
    curr = N0
    for _ in timeline:
        nxt = bass_recursive_step(curr, p_opt, q_opt, M, C)
        best_fit_vals.append(nxt)
        curr = nxt

    # 2. Monte Carlo Simulation (Probabilistisch)
    np.random.seed(42)
    # Parameter Arrays generieren
    ps = np.random.normal(p_opt, p_opt * (vol_p/100), iterations).clip(0, 1)
    qs = np.random.normal(q_opt, q_opt * (vol_q/100), iterations).clip(0, 1)
    cs = np.random.normal(C, C * (vol_c/100), iterations).clip(0, 1)

    sim_matrix = np.zeros((iterations, len(timeline)))
    
    for i in range(iterations):
        curr_sim = N0
        for t_idx, _ in enumerate(timeline):
            nxt_sim = bass_recursive_step(curr_sim, ps[i], qs[i], M, cs[i])
            sim_matrix[i, t_idx] = nxt_sim
            curr_sim = nxt_sim
    
    # Perzentile berechnen
    p05 = np.percentile(sim_matrix, 5, axis=0)
    p95 = np.percentile(sim_matrix, 95, axis=0)

    # --- PLOTLY FIGUR BAUEN (ALLES IN EINEM) ---
    fig = go.Figure()

    # A) Simulations-Trichter (Fan Chart)
    # Untere Grenze (unsichtbar)
    fig.add_trace(go.Scatter(
        x=timeline, y=p05,
        mode='lines', line=dict(width=0),
        showlegend=False, hoverinfo='skip'
    ))
    # Obere Grenze (gefüllt)
    fig.add_trace(go.Scatter(
        x=timeline, y=p95,
        mode='lines', line=dict(width=0),
        fill='tonexty', fillcolor='rgba(255, 140, 0, 0.2)', # Orange transparent
        name='Simulations-Bereich (90%)',
        hoverinfo='skip'
    ))

    # B) Solver Kurve (Best Fit)
    fig.add_trace(go.Scatter(
        x=timeline, y=best_fit_vals,
        mode='lines',
        name='Modell (Best Fit)',
        line=dict(color='#0068c9', width=3)
    ))

    # C) Echte Daten (Historie)
    fig.add_trace(go.Scatter(
        x=periods, y=actual_sales,
        mode='markers',
        name='Historische Daten',
        marker=dict(color='red', size=10, symbol='circle')
    ))

    # D) Marktpotenzial
    fig.add_hline(y=M, line_dash="dot", annotation_text=f"Marktpotenzial ({M:,.0f})")

    fig.update_layout(
        title="Integrierte Analyse: Historie, Prognose & Risiko",
        xaxis_title="Periode (t)",
        yaxis_title="Aktive Kunden N(t)",
        template="plotly_white",
        height=600,
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)
    
    # Download Button für Daten
    df_export = pd.DataFrame({
        "Periode": timeline,
        "Best_Fit": best_fit_vals,
        "Sim_Worst_Case": p05,
        "Sim_Best_Case": p95
    })
    csv = df_export.to_csv(index=False).encode('utf-8')
    st.download_button("📥 Simulations-Daten herunterladen", csv, "bass_simulation.csv", "text/csv")
