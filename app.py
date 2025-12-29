
import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from ve_core import DEFAULT_PARAMS, run_forward, choose_well_ij, prepare_phi_k
from eclipse_io import load_eclipse_phi_k_from_upload, load_eclipse_phi_k_from_uploads
from schedule_tools import build_cycle_schedule, schedule_from_dataframe, schedule_to_dataframe

st.set_page_config(page_title="VE+Darcy+Land Forward Predictor", layout="wide")
st.title("VE + Darcy + Land: Forward plume prediction (paper model)")
st.caption("NPZ or Eclipse upload • cyclic schedule builder (ton/day) • optional smoothing for display")

# -------------------------
# Plot helpers
# -------------------------
def fig_imshow(arr, title, vmin=None, vmax=None):
    fig = plt.figure(figsize=(7.2, 4.6))
    plt.title(title)
    if vmin is None:
        vmin = float(np.nanmin(arr)) if np.isfinite(arr).any() else 0.0
    if vmax is None:
        vmax = float(np.nanmax(arr)) if np.isfinite(arr).any() else 1.0
    im = plt.imshow(arr, origin="lower", vmin=vmin, vmax=vmax)
    plt.xlabel("j")
    plt.ylabel("i")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.tight_layout()
    return fig

def fig_schedule(t, q, tidx=None, title="Schedule q(t)"):
    fig = plt.figure(figsize=(7.2, 4.6))
    plt.title(title)
    plt.plot(t, q)
    if tidx is not None and 0 <= tidx < len(t):
        plt.axvline(t[tidx], linestyle="--")
    plt.xlabel("t")
    plt.ylabel("q")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def fig_timeseries(t, y, ylab, title):
    fig = plt.figure(figsize=(7.2, 4.6))
    plt.title(title)
    plt.plot(t, y)
    plt.xlabel("t")
    plt.ylabel(ylab)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

# -------------------------
# Robust box smoothing (odd-k only)
# -------------------------
def box_smooth_2d(x: np.ndarray, k: int = 7) -> np.ndarray:
    '''
    NaN-aware box filter with output SAME shape as input.
    - Forces odd k (k=2*pad+1) to avoid off-by-one broadcasting issues.
    - Uses separable integral-image sums for speed.
    '''
    if x is None:
        return None
    x = np.asarray(x, dtype=np.float32)
    if k is None or k <= 1:
        return x
    if k % 2 == 0:
        k += 1
    if k < 3:
        return x
    pad = k // 2

    w = np.isfinite(x).astype(np.float32)
    x0 = np.nan_to_num(x, nan=0.0).astype(np.float32)

    # pad with edge values (keeps plume edges stable)
    xp = np.pad(x0, ((pad, pad), (pad, pad)), mode="edge")
    wp = np.pad(w, ((pad, pad), (pad, pad)), mode="edge")

    # horizontal sums -> width W
    cs = np.cumsum(xp, axis=1)
    cs = np.pad(cs, ((0, 0), (1, 0)), mode="constant", constant_values=0.0)
    ws = np.cumsum(wp, axis=1)
    ws = np.pad(ws, ((0, 0), (1, 0)), mode="constant", constant_values=0.0)

    xh = cs[:, k:] - cs[:, :-k]
    wh = ws[:, k:] - ws[:, :-k]

    # vertical sums -> height H
    cs2 = np.cumsum(xh, axis=0)
    cs2 = np.pad(cs2, ((1, 0), (0, 0)), mode="constant", constant_values=0.0)
    ws2 = np.cumsum(wh, axis=0)
    ws2 = np.pad(ws2, ((1, 0), (0, 0)), mode="constant", constant_values=0.0)

    xv = cs2[k:, :] - cs2[:-k, :]
    wv = ws2[k:, :] - ws2[:-k, :]

    out = np.where(wv > 0, xv / (wv + 1e-12), np.nan).astype(np.float32)
    return out

# -------------------------
# Loaders
# -------------------------
def load_npz(uploaded):
    data = np.load(uploaded)
    if "phi" not in data or "k" not in data:
        raise ValueError("NPZ must contain keys: phi and k")
    phi = data["phi"]
    k = data["k"]
    meta = {kk: data[kk] for kk in data.files if kk not in ("phi", "k")}
    return phi, k, meta

def load_schedule_csv(uploaded):
    df = pd.read_csv(uploaded)
    return schedule_from_dataframe(df)

# -------------------------
# Sidebar
# -------------------------
with st.sidebar:
    st.header("1) Input dataset")
    dataset_mode = st.radio("Input type", ["NPZ (phi/k)", "Eclipse (.DATA/.GRDECL/.INC)"], index=0)

    if dataset_mode.startswith("NPZ"):
        up_npz = st.file_uploader("phi/k NPZ", type=["npz"])
        up_ecl = None
    else:
        up_npz = None
        up_ecl = st.file_uploader(
            "Upload Eclipse files (multiple): .DATA + includes (.INC/.GRDECL)",
            type=["data", "DATA", "inc", "INC", "grdecl", "GRDECL", "txt", "TXT"],
            accept_multiple_files=True,
        )

    st.divider()
    st.header("2) Schedule")
    sched_mode = st.radio("Schedule source", ["Upload CSV", "Build cyclic (ton/day)"], index=0)

    up_csv = None
    if sched_mode == "Upload CSV":
        up_csv = st.file_uploader("schedule CSV (t,q)", type=["csv"])
        normalize_q = st.checkbox("Normalize q to max(|q|)=1", value=False)
        q_scale = st.number_input("Optional scale factor (multiplies q)", value=1.0)
    else:
        st.caption("Schedule is created in ton/day, then (optionally) normalized to max|q|=1.")
        total_days = st.number_input("Total duration (days)", min_value=10, value=3650, step=10)
        dt_days = st.number_input("Timestep (days)", min_value=1, value=10, step=1)
        inj_rate = st.number_input("Injection rate (ton/day)", min_value=0.0, value=500.0, step=50.0)
        inj_days = st.number_input("Injection days per cycle", min_value=0, value=180, step=10)
        shutin_days = st.number_input("Shut-in days per cycle", min_value=0, value=30, step=5)
        prod_rate = st.number_input("Production/withdrawal rate (ton/day)", min_value=0.0, value=0.0, step=50.0)
        prod_days = st.number_input("Production days per cycle", min_value=0, value=0, step=10)
        normalize_q = st.checkbox("Normalize q to max(|q|)=1", value=True)
        q_scale = st.number_input("Optional scale factor (multiplies normalized q)", value=1.0)

    st.divider()
    st.header("3) Well placement")
    well_mode = st.selectbox("Well placement", ["max_k", "center", "manual"], index=0)
    manual_i = st.number_input("manual i", value=0, step=1)
    manual_j = st.number_input("manual j", value=0, step=1)

    st.divider()
    st.header("4) Display options")
    smooth_display = st.checkbox("Smooth display (does not change physics)", value=True)
    smooth_k = st.slider("Smoothing window k (odd)", 1, 31, 7, 2)
    if smooth_k % 2 == 0:
        st.caption(f"Even k adjusted to {smooth_k+1} internally.")
    thr_area = st.slider("Area threshold (Sg > thr)", 0.0, 0.5, 0.05, 0.01)

    st.divider()
    st.header("5) Paper parameters")
    use_defaults = st.checkbox("Use paper-calibrated defaults", value=True)
    params = dict(DEFAULT_PARAMS)
    if not use_defaults:
        for key in list(params.keys()):
            params[key] = st.number_input(key, value=float(params[key]))

    st.divider()
    run_btn = st.button("Run forward prediction", type="primary")

# -------------------------
# Read inputs
# -------------------------
phi = None
k = None
meta = {}

try:
    if dataset_mode.startswith("NPZ"):
        if up_npz is None:
            st.info("Upload an NPZ with keys `phi` and `k` to begin.")
            st.stop()
        phi, k, meta = load_npz(up_npz)
    else:
        if not up_ecl:
            st.info("Upload your Eclipse deck + include files (multiple upload).")
            st.stop()
        phi, k, meta = load_eclipse_phi_k_from_uploads(up_ecl, prefer_perm_keyword="PERMX")

except Exception as e:
    st.error(f"Failed to read inputs: {e}")
    st.stop()

# Schedule
try:
    if sched_mode == "Upload CSV":
        if up_csv is None:
            st.info("Upload a schedule CSV with columns t,q.")
            st.stop()
        t, q = load_schedule_csv(up_csv)
    else:
        t, q = build_cycle_schedule(
            total_days=int(total_days),
            dt_days=int(dt_days),
            inj_rate_ton_day=float(inj_rate),
            inj_days=int(inj_days),
            shutin_days=int(shutin_days),
            prod_rate_ton_day=float(prod_rate),
            prod_days=int(prod_days),
            normalize=bool(normalize_q),
        )

    q = (q.astype(np.float32) * np.float32(q_scale)).astype(np.float32)
    if sched_mode == "Upload CSV" and normalize_q:
        m = float(np.max(np.abs(q))) if q.size else 1.0
        if m > 0:
            q = (q / m).astype(np.float32)
except Exception as e:
    st.error(f"Failed to read schedule: {e}")
    st.stop()

# Preview inputs
colA, colB = st.columns(2)
with colA:
    st.subheader("Input: porosity (phi)")
    st.pyplot(fig_imshow(phi, f"phi | shape={phi.shape}"))
with colB:
    st.subheader("Input: permeability (k)")
    st.pyplot(fig_imshow(k, f"k | shape={k.shape}"))

# pick well
try:
    _, k_norm, mask = prepare_phi_k(phi, k)
    if well_mode == "manual":
        well_ij = (int(manual_i), int(manual_j))
    else:
        well_ij = None
    wi, wj = choose_well_ij(k_norm, mask, well_mode, ij=well_ij)
    st.caption(f"Selected well (i,j)=({wi},{wj}) | active cells={int(mask.sum())}")
except Exception as e:
    st.error(f"Input fields invalid: {e}")
    st.stop()

st.subheader("Injection schedule")
st.pyplot(fig_schedule(t, q, tidx=0))

# Offer schedule download (always)
sched_df = schedule_to_dataframe(t, q)
sched_csv_bytes = sched_df.to_csv(index=False).encode("utf-8")
st.download_button("Download schedule CSV", data=sched_csv_bytes, file_name="schedule.csv")

if not run_btn:
    st.stop()

# Run model
with st.spinner("Running VE+Darcy+Land forward model..."):
    try:
        res = run_forward(
            phi=phi,
            k=k,
            t=t,
            q=q,
            params=params,
            well_mode=well_mode,
            well_ij=(int(manual_i), int(manual_j)) if well_mode == "manual" else None,
            return_pressure=True,
            thr_area=float(thr_area),
        )
    except Exception as e:
        st.error(f"Run failed: {e}")
        st.stop()

st.success("Done.")

Nt = len(res.sg_list)
tidx = st.slider("Select timestep (tidx)", 0, max(0, Nt - 1), min(0, Nt - 1))

sg = res.sg_list[tidx]
p = res.p_list[tidx] if res.p_list is not None else None

if smooth_display:
    sg_show = box_smooth_2d(sg, k=int(smooth_k))
    p_show = box_smooth_2d(p, k=int(smooth_k)) if p is not None else None
else:
    sg_show = sg
    p_show = p

left, right = st.columns(2)
with left:
    st.subheader(f"Sg predicted | tidx={tidx}")
    st.pyplot(fig_imshow(sg_show, f"Sg predicted | tidx={tidx}", vmin=0.0, vmax=1.0))
with right:
    st.subheader(f"Pressure surrogate | tidx={tidx}")
    if p_show is None:
        st.write("Pressure output disabled.")
    else:
        st.pyplot(fig_imshow(p_show, f"p predicted | tidx={tidx}"))

col1, col2, col3 = st.columns(3)
with col1:
    st.subheader("q(t)")
    st.pyplot(fig_schedule(res.t, res.q, tidx=tidx))
with col2:
    st.subheader("Plume area")
    st.pyplot(fig_timeseries(res.t, res.area, "area (cells)", "Area time series"))
with col3:
    st.subheader("Equivalent radius")
    st.pyplot(fig_timeseries(res.t, res.r_eq, "r_eq (cells)", "Equivalent radius time series"))

st.subheader("Download results")
out_npz = io.BytesIO()
sg_stack = np.stack([np.nan_to_num(s, nan=0.0) for s in res.sg_list], axis=0).astype(np.float32)
np.savez_compressed(out_npz, sg=sg_stack, t=res.t, q=res.q, area=res.area, r_eq=res.r_eq)
st.download_button("Download predicted Sg (NPZ)", data=out_npz.getvalue(), file_name="sg_predicted.npz")

out_csv = pd.DataFrame({"t": res.t, "q": res.q, "area": res.area, "r_eq": res.r_eq}).to_csv(index=False).encode("utf-8")
st.download_button("Download plume time series (CSV)", data=out_csv, file_name="plume_timeseries.csv")

with st.expander("Debug / metadata"):
    st.json({"meta_keys": list(meta.keys()), "params": params})
