import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import minimize
import plotly.graph_objects as go

# ==============================================================================
# 0. SEITEN KONFIGURATION & GLOSSAR
# ==============================================================================
st.set_page_config(page_title="Bass Model: Solver & Simulation Unified", layout="wide")

st.title("📊 Synthetisches Bass-Modell: Analyse & Prognose")
st.markdown("""
Dieses Tool dient der **Kalibrierung (Solver)** und **Risiko-Analyse (Monte Carlo)** von Markteintrittsstrategien im B2B-Umfeld.
Es kombiniert historische Daten mit stochastischen Zukunftsszenarien und prüft auf Linearität.
""")

# --- GLOSSAR (Ausklappbar) ---
with st.expander("ℹ️  Definitionen, Formel & Abkürzungen anzeigen"):
    st.markdown("""
    ### 1. Das mathematische Modell
    Das Modell erweitert das klassische Bass-Diffusionsmodell (1969) um eine **Retention-Komponente**, um die Kundenbasis (Active Base) unter Berücksichtigung von Churn zu berechnen.
    """)
    st.latex(r"""
    N(t) = \underbrace{N(t-1) \cdot (1 - C)}_{\text{Bestand (Retention)}} + \underbrace{\left( p + q \cdot \frac{N(t-1)}{M} \right) \cdot (M - N(t-1))}_{\text{Neuakquise (Acquisition)}}
    """)
    st.markdown("""
    ### 2. Glossar der Variablen
    * **$N(t)$ (Active Base):** Die Anzahl der aktiven Kunden am Ende der Periode.
    * **$M$ (Marktpotenzial):** "Serviceable Obtainable Market". Die theoretische Obergrenze[cite: 145].
    * **$C$ (Churn Rate):** Die Abwanderungsquote pro Periode (z.B. $0.10 = 10\%$)[cite: 146].
    * **$p$ (Innovation):** Koeffizient für externe Einflüsse (Werbung/Initialkäufe)[cite: 147].
    * **$q$ (Imitation):** Koeffizient für interne Einflüsse (Mundpropaganda/Viralität)[cite: 148].
    
    ### 3. Statistische Gütekriterien
    * **$R^2$ (Bestimmtheitsmaß):** Prüft, ob die Daten einer geraden Linie folgen (Linearität). Wenn $R^2 > 0.98$, liegt meist kein viraler Effekt vor.
    * **RMSE (Root Mean Squared Error):** Die durchschnittliche Abweichung der Modell-Linie von den echten Datenpunkten. 
    * **95% CI (Confidence Interval):** Der "Risiko-Trichter". In der Simulation landen 95% aller möglichen Zukunftsszenarien in diesem Bereich (vgl. Abb. 2 der Arbeit [cite: 271]).
    """)

st.markdown("---")

# ==============================================================================
# 1. PARAMETER EINGABE (SIDEBAR)
# ==============================================================================
st.sidebar.header("1. Globale Parameter")

M = st.sidebar.number_input(
    "Marktpotenzial (M)", 
    min_value=100.0, value=100000.0, step=1000.0,
    help="Die maximale Anzahl an Kunden, die der Markt hergibt."
)

C = st.sidebar.number_input(
    "Churn Rate (C)", 
    min_value=0.0, max_value=1.0, value=0.10, step=0.01, format="%.2f",
    help="Prozentsatz der Kunden, die pro Periode abwandern."
)

N0 = st.sidebar.number_input(
    "Startwert (N0)", 
    value=0.0,
    help="Anzahl Kunden vor Beginn der Zeitrechnung (t=0)."
)

forecast_years = st.sidebar.slider(
    "Prognose-Zeitraum (Jahre)", 1, 20, 10,
    help="Wie weit soll in die Zukunft simuliert werden?"
)

# ==============================================================================
# 2. DATENEINGABE (COPY & PASTE)
# ==============================================================================
st.header("2. Historische Daten (Input)")
st.markdown("""
**Anleitung:** Kopiere deine Kundenzahlen (Active Base) aus Excel und füge sie unten in die Spalte **'Kundenanzahl (Ist)'** ein.
*Klicke dazu in die erste Zelle (Zeile 1) und drücke `Strg+V`.*
""")

if 'df_input' not in st.session_state:
    st.session_state.df_input = pd.DataFrame([{"Periode": 1, "Kundenanzahl (Ist)": 0}])

edited_df = st.data_editor(
    st.session_state.df_input, 
    num_rows="dynamic",             # Erlaubt Hinzufügen von Zeilen beim Pasten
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

# Automatische Nummerierung der Perioden (falls User nur Zahlen pastet)
if not df_clean.empty:
    df_clean = df_clean.sort_values("Periode").reset_index(drop=True)
    # Wir überschreiben die Periode sicherheitshalber mit 1, 2, 3...
    df_clean["Periode"] = range(1, len(df_clean) + 1)

actual_sales = df_clean["Kundenanzahl (Ist)"].values
periods = df_clean["Periode"].values

# ==============================================================================
# 3. LOGIK: SOLVER & SIMULATION
# ==============================================================================

def bass_recursive_step(n_prev, p, q, M, C):
    """Kern-Formel für einen Zeitschritt (Synthesized Model)."""
    retention = n_prev * (1 - C)
    market_penetration = n_prev / M
    adoption_rate = p + (q * market_penetration)
    remaining_market = M - n_prev
    new_customers = adoption_rate * remaining_market
    if new_customers < 0: new_customers = 0
    return retention + new_customers

def objective_function(params, actual_data, M, C, n_start):
    """Zielfunktion für den Solver (Minimierung SSE)."""
    p, q = params
    error = 0
    current_n = n_start
    for actual in actual_data:
        predicted_n = bass_recursive_step(current_n, p, q, M, C)
        error += (actual - predicted_n) ** 2
        current_n = predicted_n 
    return error

# State Management (damit Ergebnisse beim Slider-Bewegen bleiben)
if 'solver_result' not in st.session_state:
    st.session_state.solver_result = None

# Button zum Starten
solve_col1, solve_col2 = st.columns([1,3])
with solve_col1:
    st.write("###")
    calc_button = st.button("🚀 Modell berechnen", type="primary", use_container_width=True)

if calc_button:
    if len(actual_sales) < 3:
        st.error("⚠️ Zu wenige Datenpunkte. Bitte gib mindestens 3 Perioden ein.")
    elif np.any(actual_sales > M):
        st.error(f"⚠️ Unlogische Daten: Ein Wert ist größer als das Marktpotenzial M ({M}).")
    else:
        with st.spinner("Solver optimiert Parameter..."):
            # L-BFGS-B Algorithmus mit Bounds (0 bis 1)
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
# 4. ERGEBNISSE & VISUALISIERUNG
# ==============================================================================

if st.session_state.solver_result:
    res = st.session_state.solver_result
    p_opt, q_opt = res['p'], res['q']
    
    st.markdown("---")
    st.header("3. Ergebnis & Simulation")
    
    # A) Metriken anzeigen
    col1, col2, col3 = st.columns(3)
    col1.metric("Innovation (p)", f"{p_opt:.5f}", help="Startgeschwindigkeit")
    col2.metric("Imitation (q)", f"{q_opt:.5f}", help="Viralität / S-Kurven Krümmung")
    
    # RMSE (Fehler) berechnen
    model_check = []
    curr = N0
    for _ in periods:
        nxt = bass_recursive_step(curr, p_opt, q_opt, M, C)
        model_check.append(nxt)
        curr = nxt
    rmse = np.sqrt(np.mean((actual_sales - model_check)**2))
    col3.metric("RMSE (Fehler)", f"± {rmse:.0f}", help="Durchschnittliche Abweichung Kundenanzahl")

    # B) INTELLIGENTE INTERPRETATION (LINEAR VS. VIRAL)
    
    # 1. Linear Check (R^2 Berechnung)
    slope, intercept = np.polyfit(periods, actual_sales, 1)
    linear_trend = slope * periods + intercept
    ss_res = np.sum((actual_sales - linear_trend) ** 2)
    ss_tot = np.sum((actual_sales - np.mean(actual_sales)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

    st.write("### 4. Interpretation der Wachstumsphase")
    
    if r_squared > 0.98:
        st.warning(f"""
        ⚠️ **Diagnose: Lineares Wachstum ($R^2$ = {r_squared:.4f})**
        
        Die Daten zeigen eine **fast perfekte gerade Linie**. Der Solver hat zwar Werte berechnet, aber mathematisch liegt **kein viraler Effekt** vor.
        Dies deutet auf eine reine 'Sales-Push'-Phase hin (Standard Strategy / Option A), bei der jeder neue Kunde 'manuell' gewonnen wird, ohne dass das Schwungrad (Flywheel) der Mundpropaganda greift.
        """)
    elif q_opt < 0.001:
        st.info("""
        ℹ️ **Diagnose: Kein Viral-Effekt**
        Der Parameter **q** ist nahe 0. Das Wachstum wird primär durch Innovation (Werbung/Push) getrieben.
        """)
    elif q_opt > p_opt * 3:
        st.success("""
        🚀 **Diagnose: Virales Wachstum erkannt!**
        Der Parameter **q** (Imitation) ist signifikant stärker als **p**, was auf funktionierende Mundpropaganda oder Netzwerkeffekte hindeutet (typische S-Kurve).
        """)

    # --- SIMULATIONS EINSTELLUNGEN ---
    with st.expander("⚙️ Einstellungen für Monte-Carlo Simulation (Volatilität)", expanded=True):
        st.caption("Hier kannst du einstellen, wie unsicher die Zukunftsparameter sind (Standardabweichung in %).")
        sc1, sc2, sc3 = st.columns(3)
        vol_p = sc1.slider("Unsicherheit p (%)", 0, 50, 20)
        vol_q = sc2.slider("Unsicherheit q (%)", 0, 50, 20)
        vol_c = sc3.slider("Unsicherheit Churn (%)", 0, 50, 20)
        iterations = 1000 # Fixiert für Performance

    # --- BERECHNUNG: PROGNOSE & SIMULATION ---
    
    # Zeitachse (Historie + Zukunft)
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
    # Wir generieren 1000 Varianten von p, q, c basierend auf der Volatilität
    np.random.seed(42)
    ps = np.random.normal(p_opt, p_opt * (vol_p/100), iterations).clip(0, 1)
    qs = np.random.normal(q_opt, q_opt * (vol_q/100), iterations).clip(0, 1)
    cs = np.random.normal(C, C * (vol_c/100), iterations).clip(0, 1)

    sim_matrix = np.zeros((iterations, len(timeline)))
    
    # Simulations-Schleife
    for i in range(iterations):
        curr_sim = N0
        for t_idx, _ in enumerate(timeline):
            nxt_sim = bass_recursive_step(curr_sim, ps[i], qs[i], M, cs[i])
            sim_matrix[i, t_idx] = nxt_sim
            curr_sim = nxt_sim
    
    # Perzentile berechnen (5% = Worst Case, 95% = Best Case) für das Fan Chart
    p05 = np.percentile(sim_matrix, 5, axis=0)
    p95 = np.percentile(sim_matrix, 95, axis=0)

    # --- PLOTLY FIGUR BAUEN (ALLES IN EINEM) ---
    fig = go.Figure()

    # A) Simulations-Trichter (Fan Chart)
    # Untere Grenze (unsichtbar, dient als Basis für Fill)
    fig.add_trace(go.Scatter(
        x=timeline, y=p05,
        mode='lines', line=dict(width=0),
        showlegend=False, hoverinfo='skip'
    ))
    # Obere Grenze (gefüllt bis zur unteren Grenze)
    fig.add_trace(go.Scatter(
        x=timeline, y=p95,
        mode='lines', line=dict(width=0),
        fill='tonexty', fillcolor='rgba(255, 140, 0, 0.2)', # Orange transparent
        name='Risiko-Bereich (90% CI)',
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

    # D) Marktpotenzial Linie
    fig.add_hline(y=M, line_dash="dot", annotation_text=f"Marktpotenzial ({M:,.0f})")

    fig.update_layout(
        title="Integrierte Analyse: Historie, Modell & Risiko",
        xaxis_title="Periode (t)",
        yaxis_title="Aktive Kunden N(t)",
        template="plotly_white",
        height=600,
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)
    
    # Export Button
    df_export = pd.DataFrame({
        "Periode": timeline,
        "Best_Fit": best_fit_vals,
        "Sim_Worst_Case_5%": p05,
        "Sim_Best_Case_95%": p95
    })
    csv = df_export.to_csv(index=False).encode('utf-8')
    st.download_button("📥 Simulations-Daten herunterladen (CSV)", csv, "bass_simulation.csv", "text/csv")
