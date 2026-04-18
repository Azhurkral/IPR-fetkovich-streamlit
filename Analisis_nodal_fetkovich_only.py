import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

# === Función para IPR con Fetkovich ===
def ipr_fetkovich(Pwf_array_psi, Qg_array_m3d, pr_psi, num_points=50):
    delta_p2 = pr_psi**2 - Pwf_array_psi**2
    log_Qg = np.log(Qg_array_m3d)
    log_dp2 = np.log(delta_p2)
    slope, intercept, *_ = linregress(log_Qg, log_dp2)
    n = 1 / slope
    C = Qg_array_m3d[0] / ((pr_psi**2 - Pwf_array_psi[0]**2) ** n)
    Pwf_range = np.linspace(pr_psi, 0, num_points)
    Qg_pred = C * (pr_psi**2 - Pwf_range**2) ** n
    AOF = C * (pr_psi**2) ** n
    return Qg_pred, Pwf_range, AOF, C, n

# === Interfaz Streamlit ===
st.title("Análisis Nodal con IPR de Fetkovich")

presion_yacimiento = st.number_input("Presión del yacimiento (psi)", min_value=100.0, value=3600.0, step=10.0)

st.markdown("### Datos de prueba para IPR (mínimo 2 puntos)")
num_test_points = st.slider("Cantidad de puntos de prueba", min_value=2, max_value=5, value=3)
pwf_inputs = []
qg_inputs = []
for i in range(num_test_points):
    col1, col2 = st.columns(2)
    with col1:
        pwf_i = st.number_input(f"Pwf punto {i+1} (psi)", value=3000.0 - i*200, step=10.0, key=f"pwf_{i}")
    with col2:
        qg_i = st.number_input(f"Caudal gas punto {i+1} (m³/d)", value=300.0 + i*100.0, step=10.0, key=f"qg_{i}")
    pwf_inputs.append(pwf_i)
    qg_inputs.append(qg_i)

if st.button("Calcular curva IPR"):
    Pwf_array = np.array(pwf_inputs)
    Qg_array = np.array(qg_inputs)
    Qg_pred, Pwf_range, AOF, C, n = ipr_fetkovich(Pwf_array, Qg_array, presion_yacimiento)

    st.write(f"Constante C: {C:.6f}")
    st.write(f"Exponente n: {n:.4f}")
    st.write(f"AOF (Pwf=0): {AOF:.2f} m³/d")

    # Gráfico
    plt.figure(figsize=(8, 6))
    plt.plot(Qg_pred, Pwf_range, label='IPR (Fetkovich)', color='blue')
    plt.plot(AOF, 0, 'ro', label=f'AOF = {AOF:.2f} m3/d')
    plt.xlabel("Caudal de gas (m³/d)")
    plt.ylabel("Presión de fondo (psi)")
    plt.title("Curva IPR por Fetkovich")
    plt.grid(True)
    plt.legend()
    st.pyplot(plt)
