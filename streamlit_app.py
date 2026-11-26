import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

st.set_page_config(
    page_title="TB-SimTasik | Sistem Dinamik Penyebaran & Pengendalian TB",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #0369a1 100%);
        padding: 1.5rem 1.75rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.25rem;
    }
    .main-header h2 {
        color: #ffffff !important;
        margin: 0 0 0.35rem 0;
        font-weight: 800;
    }
    .main-header p {
        color: #cbd5e1 !important;
        margin: 0;
        font-size: 0.92rem;
    }
    .seitr-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.75rem;
        text-align: center;
    }
    .seitr-card.complete {
        background: #ecfdf5;
        border-color: #10b981;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_dataset(uploaded_bytes=None):
    if uploaded_bytes is not None:
        return pd.read_csv(uploaded_bytes)
    return pd.read_csv("jumlah_pengobatan_lengkap_semua_kasus_tuberkulosis__4.csv")


def seitr_ode(t, y, beta, alpha, delta_base, delta_boost, gamma_base, gamma_boost, mu):
    S, E, I, T, R_cum = y
    N = S + E + I + T + R_cum
    policy_switch = 1.0 / (1.0 + np.exp(-4.0 * (t - 2.3)))
    delta = delta_base + delta_boost * policy_switch
    gamma = gamma_base + gamma_boost * policy_switch

    dS = mu * N - beta * S * I / N - mu * S
    dE = beta * S * I / N - (alpha + mu) * E
    dI = alpha * E - (delta + mu) * I
    dT = delta * I - (gamma + mu) * T
    dR_cum = gamma * T
    return [dS, dE, dI, dT, dR_cum]


def run_simulation(params, n_years, N_pop, obs_init, beta_mult=1.0, delta_mult=1.0, gamma_mult=1.0):
    beta, alpha, delta_base, delta_boost, gamma_base, gamma_boost, E0, I0, T0 = params
    mu = 1.0 / 70.0
    R0 = obs_init
    S0 = max(N_pop - (E0 + I0 + T0 + R0), 1000.0)
    y0 = [S0, E0, I0, T0, R0]

    t_grid = np.arange(0, n_years + 1, dtype=float)
    sol = solve_ivp(
        seitr_ode, [0, n_years], y0, t_eval=t_grid,
        args=(
            beta * beta_mult, alpha,
            delta_base * delta_mult, delta_boost * delta_mult,
            gamma_base * gamma_mult, gamma_boost * gamma_mult, mu
        ),
        method="RK45"
    )
    if not sol.success:
        return None
    annual_new_R = np.diff(sol.y[4])
    return annual_new_R, sol


@st.cache_data
def calibrate_model(obs_tuple, N_pop):
    obs_arr = np.array(obs_tuple, dtype=float)
    n_hist = len(obs_arr)
    scale = max(obs_arr[0] / 385.0, 0.05)

    def loss(params):
        res = run_simulation(params, n_hist, N_pop, obs_arr[0])
        if res is None:
            return 1e12
        pred, _ = res
        mape = np.mean(np.abs((obs_arr - pred) / np.maximum(obs_arr, 1.0)))
        rmse = np.sqrt(np.mean((obs_arr - pred) ** 2)) / max(obs_arr.mean(), 1.0)
        return mape + 0.15 * rmse

    x0 = [18.95, 0.0568, 0.10, 0.0205, 1.998, 0.01, 6569.0 * scale, 100.0 * scale, 431.0 * scale]
    bounds = [
        (1.0, 25.0), (0.05, 2.0), (0.05, 3.0), (0.0, 4.0),
        (0.1, 2.5), (0.0, 3.0), (50.0, 30000.0), (10.0, 8000.0), (10.0, 5000.0)
    ]
    opt = minimize(loss, x0, method="L-BFGS-B", bounds=bounds)
    return opt.x


if "gamma_pct" not in st.session_state:
    st.session_state.gamma_pct = 20
if "delta_pct" not in st.session_state:
    st.session_state.delta_pct = 15
if "beta_pct" not in st.session_state:
    st.session_state.beta_pct = 0

with st.sidebar:
    st.markdown("### 🎛️ Kontrol Model & Skenario")
    uploaded_file = st.file_uploader("Unggah CSV (Opsional)", type=["csv"])
    df = load_dataset(uploaded_file)

    kecamatan_list = ["Semua Kecamatan (Kota Tasikmalaya)"] + sorted(df["nama_kecamatan"].unique().tolist())
    selected_kec = st.selectbox("Wilayah Analisis", kecamatan_list)

    st.markdown("#### Preset Kebijakan Cepat")
    c_p1, c_p2, c_p3 = st.columns(3)
    if c_p1.button("Baseline", use_container_width=True):
        st.session_state.gamma_pct, st.session_state.delta_pct, st.session_state.beta_pct = 0, 0, 0
    if c_p2.button("PMO +20%", use_container_width=True):
        st.session_state.gamma_pct, st.session_state.delta_pct, st.session_state.beta_pct = 20, 15, 0
    if c_p3.button("Drop-out", use_container_width=True):
        st.session_state.gamma_pct, st.session_state.delta_pct, st.session_state.beta_pct = -20, -10, 10

    st.markdown("#### Parameter Simulasi")
    proj_horizon = st.slider("Horizon Simulasi (Tahun dari 2020)", 6, 15, 11)
    gamma_pct = st.slider("Perubahan Pengobatan Lengkap (γ)", -40, 50, step=5, key="gamma_pct")
    delta_pct = st.slider("Perubahan Deteksi Kasus (δ)", -30, 50, step=5, key="delta_pct")
    beta_pct = st.slider("Perubahan Laju Penularan (β)", -40, 40, step=5, key="beta_pct")

    st.divider()
    st.caption("Sumber Data: Dinas Kesehatan Kota Tasikmalaya (2020–2025). Metode: System Dynamics SEITR (RK45).")

if selected_kec != "Semua Kecamatan (Kota Tasikmalaya)":
    df_filtered = df[df["nama_kecamatan"] == selected_kec].copy()
    pop_scale = len(df_filtered["puskesmas"].unique()) / max(len(df["puskesmas"].unique()), 1)
    N_pop = 740000.0 * max(pop_scale, 0.05)
else:
    df_filtered = df.copy()
    N_pop = 740000.0

annual_df = df_filtered.groupby("tahun", as_index=False)["jumlah_pengobatan"].sum()
years_hist = annual_df["tahun"].values
obs_complete = annual_df["jumlah_pengobatan"].values.astype(float)

best_params = calibrate_model(tuple(obs_complete), N_pop)
pred_hist, _ = run_simulation(best_params, len(years_hist), N_pop, obs_complete[0])

mape_val = float(np.mean(np.abs((obs_complete - pred_hist) / np.maximum(obs_complete, 1.0))) * 100)
rmse_val = float(np.sqrt(np.mean((obs_complete - pred_hist) ** 2)))

gamma_mult = 1.0 + gamma_pct / 100.0
delta_mult = 1.0 + delta_pct / 100.0
beta_mult = 1.0 + beta_pct / 100.0

r_base, sol_base = run_simulation(best_params, proj_horizon, N_pop, obs_complete[0], 1.0, 1.0, 1.0)
r_scen, sol_scen = run_simulation(best_params, proj_horizon, N_pop, obs_complete[0], beta_mult, delta_mult, gamma_mult)

proj_years = np.arange(2020, 2020 + proj_horizon)
I_base = sol_base.y[2][1:]
I_scen = sol_scen.y[2][1:]
E_scen = sol_scen.y[1][1:]
T_scen = sol_scen.y[3][1:]

st.markdown(f"""
<div class="main-header">
    <h2>🫁 TB-SimTasik: Sistem Dinamik Penyebaran & Pengendalian Tuberkulosis</h2>
    <p>Wilayah: <strong>{selected_kec}</strong> | Estimasi Populasi (N): <strong>{int(round(N_pop)):,}</strong> jiwa | Puskesmas: <strong>{df_filtered["puskesmas"].nunique()}</strong> | Model Kompartemen <strong>SEITR</strong></p>
</div>
""", unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Akurasi Kalibrasi (MAPE)", f"{mape_val:.2f}%", f"RMSE: {rmse_val:.1f} orang/thn")
k2.metric("Pengobatan Lengkap Aktual (2025)", f"{int(obs_complete[-1]):,}", f"Kumulatif 6 Thn: {int(obs_complete.sum()):,}")
k3.metric(f"Proyeksi Lengkap ({proj_years[-1]})", f"{int(round(r_scen[-1])):,}", f"{int(round(r_scen[-1] - r_base[-1])):+,} vs Baseline")
k4.metric(f"Estimasi Kasus Aktif I(t) ({proj_years[-1]})", f"{int(round(I_scen[-1])):,}", f"{int(round(I_scen[-1] - I_base[-1])):+,} vs Baseline", delta_color="inverse")

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Simulasi & Proyeksi Kebijakan",
    "📊 Analisis Historis & Spasial",
    "🧬 Struktur Model SEITR & Parameter",
    "📋 Tabel Proyeksi & Unduh CSV"
])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        fig1, ax1 = plt.subplots(figsize=(7.2, 4.3))
        ax1.plot(years_hist, obs_complete, "ko-", linewidth=2.2, markersize=6, label="Data Aktual (2020–2025)")
        ax1.plot(proj_years, r_base, "--", linewidth=2, color="#0284c7", label="Skenario Baseline")
        ax1.plot(proj_years, r_scen, "-", linewidth=2.6, color="#10b981", label="Skenario Intervensi")
        ax1.set_title("Dinamika Pengobatan Lengkap per Tahun", fontweight="bold")
        ax1.set_xlabel("Tahun")
        ax1.set_ylabel("Jumlah Pasien (Orang)")
        ax1.grid(True, alpha=0.25)
        ax1.legend()
        plt.tight_layout()
        st.pyplot(fig1)

    with c2:
        fig2, ax2 = plt.subplots(figsize=(7.2, 4.3))
        ax2.plot(proj_years, I_base, "--", linewidth=2, color="#64748b", label="Kasus Aktif - Baseline")
        ax2.plot(proj_years, I_scen, "-", linewidth=2.6, color="#ef4444", label="Kasus Aktif - Intervensi")
        ax2.set_title("Dinamika Populasi Terinfeksi Aktif I(t)", fontweight="bold")
        ax2.set_xlabel("Tahun")
        ax2.set_ylabel("Estimasi Kasus Aktif (Orang)")
        ax2.grid(True, alpha=0.25)
        ax2.legend()
        plt.tight_layout()
        st.pyplot(fig2)

    fig3, ax3 = plt.subplots(figsize=(14, 3.8))
    ax3.plot(proj_years, E_scen, "-", linewidth=2.2, color="#f59e0b", label="Infeksi Laten E(t)")
    ax3.plot(proj_years, T_scen, "-", linewidth=2.2, color="#0284c7", label="Pasien Dalam Terapi OAT T(t)")
    ax3.set_title("Dinamika Kompartemen Laten E(t) & Dalam Terapi T(t) pada Skenario Intervensi", fontweight="bold")
    ax3.set_xlabel("Tahun")
    ax3.set_ylabel("Jumlah Populasi (Orang)")
    ax3.grid(True, alpha=0.25)
    ax3.legend()
    plt.tight_layout()
    st.pyplot(fig3)

with tab2:
    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Pengobatan Lengkap Berdasarkan Jenis Kelamin")
        gender_piv = df_filtered.pivot_table(index="tahun", columns="jenis_kelamin", values="jumlah_pengobatan", aggfunc="sum").fillna(0)
        st.bar_chart(gender_piv)
    with c4:
        st.subheader("Sebaran Kumulatif per Kecamatan (2020–2025)")
        kec_grp = df.groupby("nama_kecamatan")["jumlah_pengobatan"].sum().sort_values(ascending=False)
        st.bar_chart(kec_grp)

with tab3:
    st.subheader("Diagram Alur Kompartemen Stock & Flow (SEITR)")
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.markdown('<div class="seitr-card"><div class="fw-bold text-primary">S(t) Susceptible</div><small>Rentan Tertular</small></div>', unsafe_allow_html=True)
    s2.markdown('<div class="seitr-card"><div class="fw-bold text-warning">E(t) Exposed</div><small>Infeksi Laten (β·S·I/N)</small></div>', unsafe_allow_html=True)
    s3.markdown('<div class="seitr-card"><div class="fw-bold text-danger">I(t) Infected</div><small>TB Aktif (α·E)</small></div>', unsafe_allow_html=True)
    s4.markdown('<div class="seitr-card"><div class="fw-bold text-info">T(t) Treatment</div><small>Terapi OAT (δ·I)</small></div>', unsafe_allow_html=True)
    s5.markdown('<div class="seitr-card complete"><div class="fw-bold text-success">R(t) Complete</div><small>Pengobatan Lengkap (γ·T)</small></div>', unsafe_allow_html=True)

    st.markdown("#### Parameter Model Terkalibrasi")
    param_df = pd.DataFrame({
        "Simbol": ["β", "α", "δ₀", "Δδ", "γ₀", "E₀", "I₀", "T₀"],
        "Deskripsi Parameter": [
            "Laju transmisi efektif",
            "Laju progresi infeksi laten ke TB aktif",
            "Laju deteksi kasus awal",
            "Peningkatan deteksi kasus pasca-2022",
            "Laju penyelesaian pengobatan lengkap",
            "Populasi infeksi laten awal (2020)",
            "Populasi terinfeksi aktif awal (2020)",
            "Pasien dalam terapi awal (2020)"
        ],
        "Nilai Kalibrasi": [
            round(float(best_params[0]), 4),
            round(float(best_params[1]), 4),
            round(float(best_params[2]), 4),
            round(float(best_params[3]), 4),
            round(float(best_params[4]), 4),
            int(round(best_params[6])),
            int(round(best_params[7])),
            int(round(best_params[8]))
        ],
        "Satuan": ["tahun⁻¹", "tahun⁻¹", "tahun⁻¹", "tahun⁻¹", "tahun⁻¹", "orang", "orang", "orang"]
    })
    st.dataframe(param_df, use_container_width=True, hide_index=True)

with tab4:
    obs_padded = [int(v) for v in obs_complete] + [None] * max(0, proj_horizon - len(obs_complete))
    obs_padded = obs_padded[:proj_horizon]
    out_df = pd.DataFrame({
        "Tahun": proj_years,
        "Aktual_Dinkes": obs_padded,
        "Lengkap_Baseline": np.round(r_base, 0).astype(int),
        "Lengkap_Intervensi": np.round(r_scen, 0).astype(int),
        "Kasus_Aktif_Baseline": np.round(I_base, 0).astype(int),
        "Kasus_Aktif_Intervensi": np.round(I_scen, 0).astype(int),
        "Dalam_Terapi_Intervensi": np.round(T_scen, 0).astype(int)
    })
    st.dataframe(out_df, use_container_width=True, hide_index=True)
    st.download_button(
        label="📥 Unduh Hasil Simulasi (CSV)",
        data=out_df.to_csv(index=False).encode("utf-8"),
        file_name=f"simulasi_tb_{selected_kec.lower().replace(' ', '_')}.csv",
        mime="text/csv"
    )
