import os
import json
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from flask import Flask, render_template, request, jsonify, Response

app = Flask(__name__)

CSV_PATH = "jumlah_pengobatan_lengkap_semua_kasus_tuberkulosis__4.csv"
df_global = pd.read_csv(CSV_PATH)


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


_CALIB_CACHE = {}


def get_calibrated_params(key, obs_arr, N_pop):
    if key in _CALIB_CACHE:
        return _CALIB_CACHE[key]
    n_hist = len(obs_arr)
    scale = obs_arr[0] / 385.0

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
    _CALIB_CACHE[key] = opt.x
    return opt.x


def compute_dashboard_data(selected_kec="Semua Kecamatan", proj_horizon=11, gamma_pct=20, delta_pct=15, beta_pct=0):
    if selected_kec != "Semua Kecamatan":
        df_filtered = df_global[df_global["nama_kecamatan"] == selected_kec].copy()
        pop_scale = len(df_filtered["puskesmas"].unique()) / len(df_global["puskesmas"].unique())
        N_pop = 740000.0 * max(pop_scale, 0.05)
    else:
        df_filtered = df_global.copy()
        N_pop = 740000.0

    annual_df = df_filtered.groupby("tahun", as_index=False)["jumlah_pengobatan"].sum()
    years_hist = [int(y) for y in annual_df["tahun"].values]
    obs_complete = annual_df["jumlah_pengobatan"].values.astype(float)

    best_params = get_calibrated_params(selected_kec, obs_complete, N_pop)
    pred_hist, _ = run_simulation(best_params, len(years_hist), N_pop, obs_complete[0])

    mape_val = float(np.mean(np.abs((obs_complete - pred_hist) / np.maximum(obs_complete, 1.0))) * 100)
    rmse_val = float(np.sqrt(np.mean((obs_complete - pred_hist) ** 2)))

    gamma_mult = 1.0 + gamma_pct / 100.0
    delta_mult = 1.0 + delta_pct / 100.0
    beta_mult = 1.0 + beta_pct / 100.0

    r_base, sol_base = run_simulation(best_params, proj_horizon, N_pop, obs_complete[0], 1.0, 1.0, 1.0)
    r_scen, sol_scen = run_simulation(best_params, proj_horizon, N_pop, obs_complete[0], beta_mult, delta_mult, gamma_mult)

    proj_years = [int(y) for y in range(2020, 2020 + proj_horizon)]
    I_base = sol_base.y[2][1:]
    I_scen = sol_scen.y[2][1:]
    E_scen = sol_scen.y[1][1:]
    T_scen = sol_scen.y[3][1:]

    # Agregasi Gender
    gender_piv = df_filtered.pivot_table(index="tahun", columns="jenis_kelamin", values="jumlah_pengobatan", aggfunc="sum").fillna(0)
    laki_vals = [int(gender_piv.loc[y, "LAKI-LAKI"]) if "LAKI-LAKI" in gender_piv.columns else 0 for y in years_hist]
    perempuan_vals = [int(gender_piv.loc[y, "PEREMPUAN"]) if "PEREMPUAN" in gender_piv.columns else 0 for y in years_hist]

    # Agregasi Kecamatan (Top 10)
    kec_grp = df_global.groupby("nama_kecamatan")["jumlah_pengobatan"].sum().sort_values(ascending=False)

    # Pad obs_complete with None for projection years
    obs_padded = [int(v) for v in obs_complete] + [None] * max(0, proj_horizon - len(obs_complete))
    obs_padded = obs_padded[:proj_horizon]

    table_rows = []
    for idx, yr in enumerate(proj_years):
        table_rows.append({
            "tahun": yr,
            "aktual": obs_padded[idx],
            "r_base": int(round(r_base[idx])),
            "r_scen": int(round(r_scen[idx])),
            "i_base": int(round(I_base[idx])),
            "i_scen": int(round(I_scen[idx])),
            "e_scen": int(round(E_scen[idx])),
            "t_scen": int(round(T_scen[idx])),
        })

    params_info = [
        {"symbol": "β", "name": "Laju Transmisi Efektif", "value": round(float(best_params[0]), 4), "unit": "tahun⁻¹"},
        {"symbol": "α", "name": "Laju Progresi Laten ke Aktif", "value": round(float(best_params[1]), 4), "unit": "tahun⁻¹"},
        {"symbol": "δ₀", "name": "Laju Deteksi Kasus Awal", "value": round(float(best_params[2]), 4), "unit": "tahun⁻¹"},
        {"symbol": "Δδ", "name": "Peningkatan Deteksi Pasca-2022", "value": round(float(best_params[3]), 4), "unit": "tahun⁻¹"},
        {"symbol": "γ₀", "name": "Laju Pengobatan Lengkap", "value": round(float(best_params[4]), 4), "unit": "tahun⁻¹"},
        {"symbol": "E₀", "name": "Populasi Laten Awal (2020)", "value": int(round(best_params[6])), "unit": "orang"},
        {"symbol": "I₀", "name": "Populasi Terinfeksi Aktif Awal", "value": int(round(best_params[7])), "unit": "orang"},
        {"symbol": "T₀", "name": "Pasien Dalam Terapi Awal", "value": int(round(best_params[8])), "unit": "orang"},
    ]

    return {
        "selected_kec": selected_kec,
        "proj_horizon": proj_horizon,
        "gamma_pct": gamma_pct,
        "delta_pct": delta_pct,
        "beta_pct": beta_pct,
        "n_pop": int(round(N_pop)),
        "puskesmas_count": int(df_filtered["puskesmas"].nunique()),
        "mape_val": round(mape_val, 2),
        "rmse_val": round(rmse_val, 1),
        "obs_2025": int(obs_complete[-1]),
        "total_hist": int(obs_complete.sum()),
        "end_year": proj_years[-1],
        "end_r_scen": int(round(r_scen[-1])),
        "diff_r": int(round(r_scen[-1] - r_base[-1])),
        "end_i_scen": int(round(I_scen[-1])),
        "diff_i": int(round(I_scen[-1] - I_base[-1])),
        "proj_years": proj_years,
        "obs_padded": obs_padded,
        "r_base": [int(round(v)) for v in r_base],
        "r_scen": [int(round(v)) for v in r_scen],
        "i_base": [int(round(v)) for v in I_base],
        "i_scen": [int(round(v)) for v in I_scen],
        "e_scen": [int(round(v)) for v in E_scen],
        "t_scen": [int(round(v)) for v in T_scen],
        "years_hist": years_hist,
        "laki_vals": laki_vals,
        "perempuan_vals": perempuan_vals,
        "kec_labels": kec_grp.index.tolist(),
        "kec_values": [int(v) for v in kec_grp.values],
        "table_rows": table_rows,
        "params_info": params_info,
    }


@app.route("/", methods=["GET"])
def index():
    kecamatan_list = ["Semua Kecamatan"] + sorted(df_global["nama_kecamatan"].unique().tolist())
    data = compute_dashboard_data()
    return render_template("index.html", kecamatan_list=kecamatan_list, init_data=data)


@app.route("/api/simulate", methods=["POST"])
def api_simulate():
    payload = request.get_json(force=True)
    kec = payload.get("kecamatan", "Semua Kecamatan")
    horizon = int(payload.get("horizon", 11))
    gamma_pct = int(payload.get("gamma_pct", 20))
    delta_pct = int(payload.get("delta_pct", 15))
    beta_pct = int(payload.get("beta_pct", 0))
    data = compute_dashboard_data(kec, horizon, gamma_pct, delta_pct, beta_pct)
    return jsonify(data)


@app.route("/export_csv", methods=["GET"])
def export_csv():
    kec = request.args.get("kecamatan", "Semua Kecamatan")
    horizon = int(request.args.get("horizon", 11))
    gamma_pct = int(request.args.get("gamma_pct", 20))
    delta_pct = int(request.args.get("delta_pct", 15))
    beta_pct = int(request.args.get("beta_pct", 0))
    data = compute_dashboard_data(kec, horizon, gamma_pct, delta_pct, beta_pct)
    df_out = pd.DataFrame(data["table_rows"])
    csv_str = df_out.to_csv(index=False)
    return Response(
        csv_str,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment;filename=simulasi_tb_{kec.lower().replace(' ', '_')}.csv"}
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    is_cloud = bool(
        os.environ.get("STREAMLIT_SERVER_HEADLESS")
        or os.environ.get("RAILWAY_ENVIRONMENT")
        or os.environ.get("RENDER")
        or os.environ.get("HOME") == "/home/adminuser"
    )
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=not is_cloud)
