import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import minimize
import plotly.graph_objects as go

# --- SEITEN KONFIGURATION ---
st.set_page_config(page_title="Bass Model Solver (mit Churn)", layout="wide")

st.title("📊 Synthetisches Bass-Modell Solver (mit Churn)")
st.markdown("""
Diese App berechnet die Koeffizienten **p (Innovation)** und **q (Imitation)** basierend auf der spezifischen Formel aus deiner Arbeit:
""")

# Formel anzeigen (LaTeX)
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
    step=1000.0,
    help="Die maximal mögliche Anzahl an Kunden (Serviceable Obtainable Market)."
)

C = st.sidebar.number_input(
    "Churn Rate (C)", 
    min_value=0.0, 
    max_value=1.0, 
    value=0.10, 
    step=0.01,
    format="%.2f",
    help="Prozentsatz der Kunden, die pro Periode abwandern (z.B. 0.10 für 10%)."
)

N0 = st.sidebar.number_input(
    "Startwert (N0)", 
    min_value=0.0, 
    value=0.0, 
    help="Anzahl Kunden VOR der ersten Periode. Bei Produktstart meistens 0."
)

forecast_years = st.sidebar.slider("Prognose-Zeitraum (Jahre)", 1, 20, 5)

# --- HAUPTBEREICH: DATENEINGABE ---
st.header("2. Historische Daten eingeben")
st.info("Gib hier deine bekannten Kundenanzahlen (Active Base) für die ersten Perioden ein.")

# Initiales Dataframe erstellen
if 'df_input' not in st.session_state:
    data = {
        "Periode": [1, 2, 3, 4],
        "Kundenanzahl (Ist)": [1500, 3800, 8900, 15500]
    }
    st.session_state.df_input = pd.DataFrame(data)

# Editor für die Tabelle
edited_df = st.data_editor(
    st.session_state.df_input, 
    num_rows="dynamic", 
    hide_index=True,
    column_config={
        "Periode": st.column_config.NumberColumn(format="%d", step=1),
        "Kundenanzahl (Ist)": st.column_config.NumberColumn(min_value=0, format="%d")
    }
)

# Daten extrahieren und sortieren
df_clean = edited_df.sort_values("Periode").dropna()
actual_sales = df_clean["Kundenanzahl (Ist)"].values
periods = df_clean["Periode"].values

# --- LOGIK: BASS FUNKTION ---
def bass_recursive_step(n_prev, p, q, M, C):
    """
    Berechnet N(t) basierend auf N(t-1) gemäß der Formel.
    """
    # 1. Retention Component: Wer bleibt übrig?
    retention = n_prev * (1 - C)
    
    # 2. Acquisition Component: Wer kommt neu dazu?
    # Anteil der bisherigen Adoption am Marktpotenzial
    market_penetration = n_prev / M
    
    # Adoptionswahrscheinlichkeit * Restmarkt
    adoption_rate = p + (q * market_penetration)
    remaining_market = M - n_prev
    
    new_customers = adoption_rate * remaining_market
    
    # Schutz vor negativen Werten (falls Modellgrenzen überschritten werden)
    if new_customers < 0: new_customers = 0
    
    return retention + new_customers

def objective_function(params, actual_data, M, C, n_start):
    """
    Fehlerfunktion, die vom Solver minimiert wird.
    Sum of Squared Errors (SSE) zwischen Modell und Realität.
    """
    p, q = params
    error = 0
    current_n = n_start
    
    # Wir simulieren die Kurve basierend auf den Parametern
    # WICHTIG: Wir nutzen hier den 'Simulation Error' (Pfadabhängigkeit),
    # das führt oft zu stabileren p/q Werten bei S-Kurven als One-Step-Ahead.
    for actual in actual_data:
        predicted_n = bass_recursive_step(current_n, p, q, M, C)
        
        # Quadratischen Fehler addieren
        error += (actual - predicted_n) ** 2
        
        # Für den nächsten Schritt setzen wir den berechneten Wert ein (Simulation)
        # Man könnte auch 'actual' einsetzen, aber Simulation erzwingt eine glatte Kurve.
        current_n = predicted_n 
        
    return error

# --- SOLVER AUSFÜHREN ---
solve_col1, solve_col2 = st.columns([1, 2])

with solve_col1:
    st.write("###")
    calc_button = st.button("🚀 Parameter berechnen", type="primary")

if calc_button:
    if len(actual_sales) < 3:
        st.error("Bitte gib mindestens 3 Datenpunkte ein, um eine verlässliche Schätzung zu erhalten.")
    elif np.any(actual_sales > M):
        st.error(f"Fehler: Einer deiner Datenpunkte ist größer als das Marktpotenzial M ({M}).")
    else:
        with st.spinner("Solver optimiert p und q..."):
            # Startwerte schätzen (Heuristik)
            initial_guess = [0.03, 0.38] # Typische Bass-Werte
            
            # Grenzen: p und q müssen zwischen 0 und 1 liegen
            bounds = [(0.0, 1.0), (0.0, 1.0)]
            
            # Optimierung starten
            result = minimize(
                objective_function, 
                initial_guess, 
                args=(actual_sales, M, C, N0),
                bounds=bounds,
                method='L-BFGS-B' # Guter Algorithmus für Bounds
            )
            
            if result.success:
                p_opt, q_opt = result.x
                
                st.success("Lösung gefunden!")
                
                # --- ERGEBNISSE ANZEIGEN ---
                col1, col2, col3 = st.columns(3)
                col1.metric("Innovation (p)", f"{p_opt:.6f}")
                col2.metric("Imitation (q)", f"{q_opt:.6f}")
                col3.metric("Fehler (SSE)", f"{result.fun:.2f}")
                
                st.info(f"Interpretation: p={p_opt:.2%} (Werbung/Initial), q={q_opt:.2%} (Viralität/Mundpropaganda)")

                # --- PROGNOSE ERSTELLEN ---
                # Wir erstellen nun die komplette Kurve (Historie + Zukunft)
                total_periods = int(max(periods) + forecast_years)
                # Wenn periods z.B. bei 1 startet, wollen wir bis max+forecast laufen
                
                # Zeitachse generieren
                forecast_timeline = range(1, total_periods + 1)
                
                model_values = []
                current_n = N0
                
                # Berechnung der Modellwerte über die Zeit
                for t in forecast_timeline:
                    next_n = bass_recursive_step(current_n, p_opt, q_opt, M, C)
                    model_values.append(next_n)
                    current_n = next_n
                
                # DataFrame für Plot
                df_result = pd.DataFrame({
                    "Periode": list(forecast_timeline),
                    "Modell_Prognose": model_values
                })
                
                # Historische Daten zum Plot hinzufügen
                # Wir mappen die echten Daten auf die korrekten Perioden
                df_actual = pd.DataFrame({
                    "Periode": periods,
                    "Ist_Daten": actual_sales
                })
                
                df_final = pd.merge(df_result, df_actual, on="Periode", how="left")
                
                # --- PLOTLY CHART ---
                fig = go.Figure()
                
                # Prognose Linie
                fig.add_trace(go.Scatter(
                    x=df_final["Periode"], 
                    y=df_final["Modell_Prognose"],
                    mode='lines',
                    name='Bass Modell Prognose',
                    line=dict(color='blue', width=3)
                ))
                
                # Ist-Daten Punkte
                fig.add_trace(go.Scatter(
                    x=df_final["Periode"], 
                    y=df_final["Ist_Daten"],
                    mode='markers',
                    name='Historische Daten',
                    marker=dict(color='red', size=12, symbol='circle')
                ))
                
                # Marktpotenzial Linie
                fig.add_hline(y=M, line_dash="dot", annotation_text="Marktpotenzial (M)", annotation_position="top left")
                
                fig.update_layout(
                    title="Modell-Fit und Prognose (Active Base)",
                    xaxis_title="Periode (t)",
                    yaxis_title="Aktive Kunden N(t)",
                    template="plotly_white",
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # --- TABELLE AUSGEBEN ---
                st.subheader("Detaillierte Datentabelle")
                
                # Tabelle formatieren für schöne Anzeige
                df_display = df_final.copy()
                df_display["Modell_Prognose"] = df_display["Modell_Prognose"].round(0)
                df_display["Abweichung"] = df_display["Ist_Daten"] - df_display["Modell_Prognose"]
                
                st.dataframe(df_display, use_container_width=True)
                
            else:
                st.error("Der Solver konnte keine Lösung finden. Bitte prüfe deine Daten auf Plausibilität (z.B. ob sie dem Marktpotenzial widersprechen).")