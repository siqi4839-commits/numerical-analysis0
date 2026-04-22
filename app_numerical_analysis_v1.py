# -*- coding: utf-8 -*-
"""
运动能量推演系统（数值分析增强版）
修改点：
1. GPR 核参数 l、sigma_f 通过轻量留一交叉验证自动选择
2. H_rest 由用户输入
3. 速度不确定性显式传播到心率层（中值/上界/下界）
4. 热量模型改为 HRR -> VO2 -> kcal，用户输入年龄并选择体能等级决定 VO2max
5. 基于累计热量曲线求解首次达到目标卡路里的时刻；若未达成则直接提示
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ─────────────────────────────────────────────
# 页面配置
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="运动能量推演系统",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# 全局样式
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
    background: #F6F8FB !important;
    color: #1F2937 !important;
    font-family: 'Inter', sans-serif !important;
}
.main .block-container {
    padding-top: 1.6rem !important;
    padding-bottom: 2rem !important;
}
p, li, div, span, label {
    font-size: 15px !important;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FCFDFF 0%, #F8FAFC 100%) !important;
    border-right: 1px solid #E5E7EB !important;
}
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4 {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px !important;
    letter-spacing: 0.08em !important;
    color: #64748B !important;
    font-weight: 600 !important;
    margin-bottom: 8px !important;
}
[data-testid="stSidebar"] .stDataFrame,
[data-testid="stSidebar"] [data-testid="stDataEditor"] {
    background: #FFFFFF !important;
    border: 1px solid #DDE3EC !important;
    border-radius: 12px !important;
    overflow: hidden !important;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.04) !important;
}
[data-testid="stSidebar"] hr {
    border-color: #E5E7EB !important;
}
.sidebar-caption {
    font-size: 12px;
    color: #64748B;
    margin-bottom: 10px;
    line-height: 1.65;
}
.sidebar-help {
    background: #F8FBFF;
    border: 1px solid #D8E7FF;
    border-radius: 12px;
    padding: 10px 12px;
    margin: 8px 0 14px 0;
    color: #475569;
    font-size: 12px;
    line-height: 1.7;
}
.sidebar-help strong {
    color: #2563EB;
    font-weight: 700;
}
.param-tip {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #2563EB;
    border-radius: 12px;
    padding: 10px 12px;
    margin: 6px 0 12px 0;
    color: #475569;
    font-size: 12px;
    line-height: 1.7;
}
.param-tip span {
    color: #0F172A;
    font-weight: 600;
}
.header-wrap {
    display: flex;
    align-items: baseline;
    gap: 14px;
    padding: 4px 0 20px;
    border-bottom: 1px solid #E5E7EB;
    margin-bottom: 22px;
}
.header-sys {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.12em;
    color: #2563EB;
}
.header-title {
    font-size: 28px;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: 0.01em;
}
.header-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #64748B;
    margin-left: auto;
}
.status-bar {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 12px 16px;
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    margin-bottom: 20px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: #475569;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.04);
}
.status-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #10B981;
    box-shadow: 0 0 0 4px rgba(16, 185, 129, 0.12);
    flex-shrink: 0;
}
.chart-section {
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 10px;
}
.chart-mod {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.06em;
    color: #2563EB;
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-radius: 999px;
    padding: 4px 10px;
}
.chart-title {
    font-size: 16px;
    font-weight: 600;
    color: #0F172A;
}
.metric-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin-top: 10px;
}
.metric-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
}
.metric-card.amber { border-top: 3px solid #F59E0B; }
.metric-card.green { border-top: 3px solid #10B981; }
.metric-card.red { border-top: 3px solid #DC2626; }
.metric-card:not(.amber):not(.green):not(.red) { border-top: 3px solid #2563EB; }
.metric-label {
    font-size: 13px;
    color: #64748B;
    margin-bottom: 10px;
    font-weight: 600;
}
.metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 28px;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.1;
}
.metric-unit {
    font-size: 14px;
    font-weight: 500;
    color: #64748B;
    margin-left: 4px;
}
.metric-sub {
    font-size: 13px;
    color: #64748B;
    margin-top: 8px;
}
.section-divider {
    border: none;
    border-top: 1px solid #E5E7EB;
    margin: 22px 0;
}
.info-panel {
    margin-top: 14px;
    padding: 14px 18px;
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    font-family:'JetBrains Mono',monospace;
    font-size: 12px;
    color:#64748B;
    letter-spacing: 0.02em;
    line-height: 2;
    box-shadow:0 8px 24px rgba(15,23,42,0.05);
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# 页头
# ─────────────────────────────────────────────
st.markdown("""
<div class="header-wrap">
  <span class="header-sys">MEIS</span>
  <span class="header-title">运动能量推演系统</span>
  <span class="header-badge">GPR自适应选参 · RK4 · 数值积分 · Brent求根</span>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# 侧栏
# ─────────────────────────────────────────────
st.sidebar.markdown("<h3>基础参数</h3>", unsafe_allow_html=True)
st.sidebar.markdown("""
<div class="sidebar-help">
<strong>如何修改？</strong><br>
体重影响热量换算；目标热量用于判断这次运动中是否达成目标；年龄与静息心率共同决定强度归一化。
</div>
""", unsafe_allow_html=True)
weight = st.sidebar.slider("体重（kg）", 40.0, 120.0, 60.0, 0.5)
age = st.sidebar.slider("年龄（岁）", 12, 80, 22, 1)
target_cal = st.sidebar.slider("目标热量（kcal）", 50.0, 800.0, 300.0, 10.0)
H_rest = st.sidebar.slider("静息心率 H_rest（bpm）", 40.0, 100.0, 70.0, 1.0)

st.sidebar.markdown("---")
st.sidebar.markdown("<h3>微分方程参数</h3>", unsafe_allow_html=True)
st.sidebar.markdown("""
<div class="sidebar-help">
<strong>参数解释</strong><br>
α：速度对心率上升的驱动强度。<br>
β：运动减弱后心率恢复的速度。
</div>
""", unsafe_allow_html=True)
alpha = st.sidebar.slider("心率上升系数 α", 0.5, 5.0, 2.5, 0.1)
beta = st.sidebar.slider("恢复系数 β", 0.02, 0.8, 0.15, 0.01)

st.sidebar.markdown("---")
st.sidebar.markdown("<h3>体能等级</h3>", unsafe_allow_html=True)
st.sidebar.markdown("""
<div class="sidebar-help">
<strong>VO₂max 设定</strong><br>
用户只需选择体能等级，系统用该等级的典型 VO₂max 作为热量换算依据。
</div>
""", unsafe_allow_html=True)
fitness_level = st.sidebar.selectbox(
    "体能等级",
    ["入门", "普通", "良好", "优秀"],
    index=1
)

st.sidebar.markdown("---")
st.sidebar.markdown("<h3>数据节点</h3>", unsafe_allow_html=True)
st.sidebar.markdown(
    '<p class="sidebar-caption">这里填写“时间—速度”数据点。单击单元格可修改，底部空行可新增，系统会自动按时间排序。</p>',
    unsafe_allow_html=True
)
default_df = pd.DataFrame({
    "时间_min": [0.0, 10.0, 25.0, 35.0, 45.0],
    "速度_kmh": [0.0, 12.0, 15.5, 8.0, 0.0],
})
edited_df = st.sidebar.data_editor(default_df, num_rows="dynamic", use_container_width=True)

# ─────────────────────────────────────────────
# 数据清洗
# ─────────────────────────────────────────────
edited_df = (
    edited_df
    .sort_values("时间_min")
    .drop_duplicates("时间_min")
    .dropna()
    .reset_index(drop=True)
)

if len(edited_df) < 2:
    st.error("⚠ 至少需要 2 个有效数据节点才能继续计算。")
    st.stop()

X_train = edited_df["时间_min"].to_numpy(dtype=float).reshape(-1, 1)
y_train = edited_df["速度_kmh"].to_numpy(dtype=float).reshape(-1, 1)
t_train = X_train.flatten()
v_train = y_train.flatten()

if np.any(np.diff(t_train) <= 0):
    st.error("⚠ 时间节点必须严格递增。")
    st.stop()

# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────
def rbf_kernel(X1, X2, l, sigma_f):
    sq = (np.sum(X1**2, axis=1).reshape(-1, 1)
          + np.sum(X2**2, axis=1)
          - 2 * X1 @ X2.T)
    return sigma_f**2 * np.exp(-0.5 * sq / max(l**2, 1e-12))

def gp_predict(Xtr, ytr, Xte, l, sigma_f, sigma_n):
    K = rbf_kernel(Xtr, Xtr, l, sigma_f) + (sigma_n**2) * np.eye(len(Xtr))
    Ks = rbf_kernel(Xtr, Xte, l, sigma_f)
    Kss = rbf_kernel(Xte, Xte, l, sigma_f)
    jitter = 1e-8
    try:
        L = np.linalg.cholesky(K + jitter * np.eye(len(Xtr)))
    except np.linalg.LinAlgError:
        K = K + 1e-6 * np.eye(len(Xtr))
        L = np.linalg.cholesky(K)
    alpha_gp = np.linalg.solve(L.T, np.linalg.solve(L, ytr))
    mu = (Ks.T @ alpha_gp).flatten()
    v_cov = np.linalg.solve(L, Ks)
    cov = Kss - v_cov.T @ v_cov
    std = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return mu, std, K, Ks, Kss, L, cov

def select_gp_params_cv(Xtr, ytr):
    t = Xtr.flatten()
    y = ytr.flatten()
    n = len(t)

    time_gaps = np.diff(t)
    median_gap = float(np.median(time_gaps)) if len(time_gaps) > 0 else 10.0
    span_t = max(float(t.max() - t.min()), 1.0)
    speed_scale = max(float(np.std(y, ddof=0)), float((y.max() - y.min()) / 4.0), 1.0)

    l_candidates = sorted(set([
        max(0.2, 0.5 * median_gap),
        max(0.2, 1.0 * median_gap),
        max(0.2, 1.5 * median_gap),
        max(0.2, 2.0 * median_gap),
        max(0.2, 0.25 * span_t),
        max(0.2, 0.4 * span_t),
    ]))
    sigma_candidates = sorted(set([
        max(0.5, 0.5 * speed_scale),
        max(0.5, 0.8 * speed_scale),
        max(0.5, 1.0 * speed_scale),
        max(0.5, 1.2 * speed_scale),
        max(0.5, 1.5 * speed_scale),
    ]))
    sigma_n = max(0.15, 0.05 * max(abs(y.max()), 1.0))

    best = None
    best_rmse = np.inf

    for l in l_candidates:
        for sigma_f in sigma_candidates:
            sq_err = []
            ok = True
            for i in range(n):
                mask = np.ones(n, dtype=bool)
                mask[i] = False
                X_sub = Xtr[mask]
                y_sub = ytr[mask]
                X_val = Xtr[[i]]
                y_val = float(ytr[i, 0])
                try:
                    mu_val, _, *_ = gp_predict(X_sub, y_sub, X_val, l, sigma_f, sigma_n)
                    pred = float(mu_val[0])
                    sq_err.append((pred - y_val) ** 2)
                except Exception:
                    ok = False
                    break
            if ok and sq_err:
                rmse = float(np.sqrt(np.mean(sq_err)))
                if rmse < best_rmse:
                    best_rmse = rmse
                    best = (l, sigma_f, sigma_n)

    if best is None:
        best = (max(median_gap, 1.0), max(speed_scale, 1.0), sigma_n)
        best_rmse = float("nan")
    return best[0], best[1], best[2], best_rmse, l_candidates, sigma_candidates

def rk4_solver(v_arr, H0, dt, alpha, beta, H_rest):
    H = np.empty(len(v_arr), dtype=float)
    H[0] = H0
    for i in range(len(v_arr) - 1):
        vi = float(v_arr[i])
        vn = float(v_arr[i + 1])
        vm = (vi + vn) / 2.0
        k1 = alpha * vi - beta * (H[i] - H_rest)
        k2 = alpha * vm - beta * (H[i] + dt * k1 / 2.0 - H_rest)
        k3 = alpha * vm - beta * (H[i] + dt * k2 / 2.0 - H_rest)
        k4 = alpha * vn - beta * (H[i] + dt * k3 - H_rest)
        H[i + 1] = H[i] + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return np.maximum(H, H_rest)

def simpson_trapezoid_cumulative(rate, dt):
    out = np.zeros(len(rate), dtype=float)
    for i in range(1, len(rate)):
        if i % 2 == 0 and i >= 2:
            out[i] = out[i - 2] + (dt / 3.0) * (rate[i - 2] + 4.0 * rate[i - 1] + rate[i])
        else:
            out[i] = out[i - 1] + (dt / 2.0) * (rate[i - 1] + rate[i])
    return out

def interp_from_grid(t_target, t_grid, y_grid):
    idx = int(np.searchsorted(t_grid, t_target))
    if idx <= 0:
        return float(y_grid[0])
    if idx >= len(t_grid):
        return float(y_grid[-1])
    t0, t1 = float(t_grid[idx - 1]), float(t_grid[idx])
    y0, y1 = float(y_grid[idx - 1]), float(y_grid[idx])
    frac = (t_target - t0) / (t1 - t0)
    return y0 + frac * (y1 - y0)

def brent(f, a, b, tol=1e-4, max_iter=60):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        return None
    if fa == 0:
        return a
    if fb == 0:
        return b
    if abs(fa) < abs(fb):
        a, b, fa, fb = b, a, fb, fa
    c, fc = a, fa
    d = e = b - a

    for _ in range(max_iter):
        if fb == 0:
            return b
        if fa * fb > 0:
            a, fa = c, fc
            d = e = b - a
        if abs(fa) < abs(fb):
            c, fc = b, fb
            b, fb = a, fa
            a, fa = c, fc

        m = 0.5 * (a - b)
        tol_act = 2 * np.finfo(float).eps * abs(b) + tol / 2
        if abs(m) <= tol_act:
            return b

        if abs(e) >= tol_act and abs(fc) > abs(fb):
            s = fb / fc
            if a == c:
                p = 2 * m * s
                q = 1 - s
            else:
                q = fc / fa
                r = fb / fa
                p = s * (2 * m * q * (q - r) - (b - c) * (r - 1))
                q = (q - 1) * (r - 1) * (s - 1)
            if p > 0:
                q = -q
            p = abs(p)
            if 2 * p < min(3 * m * q - abs(tol_act * q), abs(e * q)):
                e = d
                d = p / q
            else:
                d = m
                e = m
        else:
            d = m
            e = m

        c, fc = b, fb
        if abs(d) > tol_act:
            b += d
        else:
            b += tol_act if m > 0 else -tol_act
        fb = f(b)

    return b

def first_reach_time(cumulative_arr, t_grid, target):
    if float(cumulative_arr[-1]) < target:
        return None
    def f(t):
        return interp_from_grid(t, t_grid, cumulative_arr) - target
    return brent(f, float(t_grid[0]), float(t_grid[-1]), tol=1e-4, max_iter=60)

# ─────────────────────────────────────────────
# 自适应 GPR 选参
# ─────────────────────────────────────────────
best_l, best_sigma_f, sigma_n, cv_rmse, l_cands, sf_cands = select_gp_params_cv(X_train, y_train)

# 预测时间窗：根据用户数据自适应外延，但只用于结果显示
extra_time = max(10.0, 0.25 * float(t_train.max() - t_train.min()))
T_max = float(t_train.max() + extra_time)

N_dense = 240
X_test = np.linspace(0.0, T_max, N_dense).reshape(-1, 1)
t_flat = X_test.flatten()
dt = float(t_flat[1] - t_flat[0])

mu_v, std_v, K, K_s, K_ss, L, v_cov = gp_predict(X_train, y_train, X_test, best_l, best_sigma_f, sigma_n)
mu_v = np.maximum(mu_v, 0.0)
v_upper = np.maximum(mu_v + 2.0 * std_v, 0.0)
v_lower = np.maximum(mu_v - 2.0 * std_v, 0.0)

# ─────────────────────────────────────────────
# 心率层（上下界传播）
# ─────────────────────────────────────────────
H_mid = rk4_solver(mu_v, H_rest, dt, alpha, beta, H_rest)
H_up = rk4_solver(v_upper, H_rest, dt, alpha, beta, H_rest)
H_low = rk4_solver(v_lower, H_rest, dt, alpha, beta, H_rest)

# ─────────────────────────────────────────────
# 热量模型：HRR -> VO2 -> kcal
# ─────────────────────────────────────────────
H_max = max(220.0 - float(age), H_rest + 20.0)
vo2max_map = {
    "入门": 30.0,
    "普通": 38.0,
    "良好": 46.0,
    "优秀": 55.0,
}
VO2_rest = 3.5
VO2_max = vo2max_map[fitness_level]

def calorie_rate_from_hr(H_arr, weight, H_rest, H_max, VO2_max, VO2_rest=3.5):
    denom = max(H_max - H_rest, 1e-6)
    r = np.clip((H_arr - H_rest) / denom, 0.0, 1.0)
    VO2 = VO2_rest + r * (VO2_max - VO2_rest)
    kcal_rate = weight * np.maximum(VO2 - VO2_rest, 0.0) / 200.0
    return kcal_rate, r, VO2

cal_rate_mid, hrr_mid, vo2_mid = calorie_rate_from_hr(H_mid, weight, H_rest, H_max, VO2_max, VO2_rest)
cal_rate_up, hrr_up, vo2_up = calorie_rate_from_hr(H_up, weight, H_rest, H_max, VO2_max, VO2_rest)
cal_rate_low, hrr_low, vo2_low = calorie_rate_from_hr(H_low, weight, H_rest, H_max, VO2_max, VO2_rest)

cum_cal_mid = simpson_trapezoid_cumulative(cal_rate_mid, dt)
cum_cal_up = simpson_trapezoid_cumulative(cal_rate_up, dt)
cum_cal_low = simpson_trapezoid_cumulative(cal_rate_low, dt)

total_cal = float(cum_cal_mid[-1])
total_cal_up = float(cum_cal_up[-1])
total_cal_low = float(cum_cal_low[-1])

# ─────────────────────────────────────────────
# 目标达成时刻分析（修改点5）
# ─────────────────────────────────────────────
goal_time_mid = first_reach_time(cum_cal_mid, t_flat, target_cal)
goal_time_up = first_reach_time(cum_cal_up, t_flat, target_cal)
goal_time_low = first_reach_time(cum_cal_low, t_flat, target_cal)
goal_achieved = goal_time_mid is not None

# ─────────────────────────────────────────────
# 状态栏
# ─────────────────────────────────────────────
node_count = len(edited_df)
cv_text = f"{cv_rmse:.3f}" if np.isfinite(cv_rmse) else "N/A"
st.markdown(f"""
<div class="status-bar">
  <span class="status-dot"></span>
  <span>系统已就绪</span>
  <span style="margin-left:16px;color:#94A3B8;">·</span>
  <span style="margin-left:16px;">数据节点：{node_count}</span>
  <span style="margin-left:16px;color:#94A3B8;">·</span>
  <span style="margin-left:16px;">核参数 l={best_l:.2f}</span>
  <span style="margin-left:16px;color:#94A3B8;">·</span>
  <span style="margin-left:16px;">σ_f={best_sigma_f:.2f}</span>
  <span style="margin-left:16px;color:#94A3B8;">·</span>
  <span style="margin-left:16px;">CV误差={cv_text}</span>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# 图表通用样式
# ─────────────────────────────────────────────
BLUE = "#2563EB"
AMBER = "#F59E0B"
GREEN = "#10B981"
RED = "#DC2626"
GRID_C = "rgba(226, 232, 240, 0.9)"

LAYOUT_BASE = dict(
    template="plotly_white",
    plot_bgcolor="#FFFFFF",
    paper_bgcolor="#FFFFFF",
    font=dict(family="Inter, sans-serif", color="#334155", size=13),
    margin=dict(l=16, r=16, t=12, b=12),
    xaxis=dict(showgrid=True, gridwidth=1, gridcolor=GRID_C, zeroline=False,
               linecolor="#CBD5E1", title_font=dict(size=14, color="#334155"),
               tickfont=dict(size=12, color="#475569")),
    yaxis=dict(showgrid=True, gridwidth=1, gridcolor=GRID_C, zeroline=False,
               linecolor="#CBD5E1", title_font=dict(size=14, color="#334155"),
               tickfont=dict(size=12, color="#475569")),
    legend=dict(font=dict(size=12, family="Inter, sans-serif", color="#475569"),
                bgcolor="rgba(255,255,255,0.85)", borderwidth=0,
                orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#CBD5E1",
                    font=dict(family="Inter, sans-serif", size=12, color="#1F2937")),
    hovermode="x unified",
)

# ─────────────────────────────────────────────
# 图1：速度重建
# ─────────────────────────────────────────────
st.markdown("""
<div class="chart-section">
  <span class="chart-mod">MOD 01</span>
  <span class="chart-title">速度重建曲线与不确定性区间</span>
</div>
""", unsafe_allow_html=True)

fig1 = go.Figure()
fig1.add_trace(go.Scatter(
    x=np.concatenate([t_flat, t_flat[::-1]]),
    y=np.concatenate([v_upper, v_lower[::-1]]),
    fill="toself",
    fillcolor="rgba(37,99,235,0.10)",
    line=dict(color="rgba(0,0,0,0)"),
    name="速度区间（±2σ）",
    hoverinfo="skip"
))
fig1.add_trace(go.Scatter(
    x=t_flat, y=mu_v, mode="lines",
    line=dict(color=BLUE, width=2.0),
    name="速度中值"
))
fig1.add_trace(go.Scatter(
    x=t_train, y=v_train, mode="markers",
    marker=dict(color=RED, size=8, symbol="square", line=dict(color="#FFFFFF", width=1.2)),
    name="原始数据点"
))
fig1.update_layout(**LAYOUT_BASE, height=240, yaxis_title="速度（km/h）", xaxis_title="时间（分钟）")
st.plotly_chart(fig1, use_container_width=True)

# ─────────────────────────────────────────────
# 图2：心率曲线
# ─────────────────────────────────────────────
st.markdown("""
<div class="chart-section">
  <span class="chart-mod">MOD 02</span>
  <span class="chart-title">心率动态响应曲线与传播区间</span>
</div>
""", unsafe_allow_html=True)

fig2 = go.Figure()
fig2.add_trace(go.Scatter(
    x=np.concatenate([t_flat, t_flat[::-1]]),
    y=np.concatenate([H_up, H_low[::-1]]),
    fill="toself",
    fillcolor="rgba(245,158,11,0.14)",
    line=dict(color="rgba(0,0,0,0)"),
    name="心率区间"
))
fig2.add_trace(go.Scatter(
    x=t_flat, y=H_mid, mode="lines",
    line=dict(color=AMBER, width=2.0),
    name="心率中值"
))
fig2.add_trace(go.Scatter(
    x=t_flat, y=np.full_like(t_flat, H_rest),
    mode="lines", line=dict(color="#94A3B8", width=1.2, dash="dash"),
    name=f"静息心率 = {H_rest:.0f} bpm"
))
fig2.update_layout(**LAYOUT_BASE, height=220, yaxis_title="心率（bpm）", xaxis_title="时间（分钟）")
st.plotly_chart(fig2, use_container_width=True)

# ─────────────────────────────────────────────
# 图3：累计热量与目标分析
# ─────────────────────────────────────────────
st.markdown("""
<div class="chart-section">
  <span class="chart-mod">MOD 03</span>
  <span class="chart-title">累计热量曲线与目标达成时刻</span>
</div>
""", unsafe_allow_html=True)

fig3 = go.Figure()
fig3.add_trace(go.Scatter(
    x=np.concatenate([t_flat, t_flat[::-1]]),
    y=np.concatenate([cum_cal_up, cum_cal_low[::-1]]),
    fill="toself",
    fillcolor="rgba(16,185,129,0.12)",
    line=dict(color="rgba(0,0,0,0)"),
    name="累计热量区间"
))
fig3.add_trace(go.Scatter(
    x=t_flat, y=cum_cal_mid, mode="lines",
    line=dict(color=GREEN, width=2.0),
    name="累计热量中值"
))
fig3.add_trace(go.Scatter(
    x=t_flat, y=np.full_like(t_flat, target_cal),
    mode="lines", line=dict(color=RED, width=1.3, dash="dash"),
    name=f"目标热量 = {target_cal:.0f} kcal"
))
if goal_achieved:
    fig3.add_vline(x=goal_time_mid, line_width=1.5, line_dash="dot", line_color=RED)
    fig3.add_annotation(
        x=goal_time_mid,
        y=max(target_cal * 0.6, 1),
        text=f"首次达成：{goal_time_mid:.2f} 分钟",
        showarrow=False,
        font=dict(color=RED, size=12, family="Inter, sans-serif"),
        bgcolor="#FEF2F2",
        bordercolor="#FECACA",
        borderwidth=1,
        borderpad=5,
    )
fig3.update_layout(**LAYOUT_BASE, height=250, yaxis_title="累计热量（kcal）", xaxis_title="时间（分钟）")
st.plotly_chart(fig3, use_container_width=True)

# ─────────────────────────────────────────────
# 结果面板
# ─────────────────────────────────────────────
st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
st.markdown("""
<div style="font-family:'JetBrains Mono',monospace;font-size:10px;letter-spacing:0.12em;
            text-transform:uppercase;color:#64748B;margin-bottom:14px;">
  结果输出
</div>
""", unsafe_allow_html=True)

goal_mid_text = f"{goal_time_mid:.2f}" if goal_time_mid is not None else "未达成"
goal_up_text = f"{goal_time_up:.2f}" if goal_time_up is not None else "未达成"
goal_low_text = f"{goal_time_low:.2f}" if goal_time_low is not None else "未达成"

st.markdown(f"""
<div class="metric-grid">
  <div class="metric-card">
    <div class="metric-label">总累计热量</div>
    <div class="metric-value">{total_cal:.1f}<span class="metric-unit">kcal</span></div>
    <div class="metric-sub">本次运动结束时的累计热量中值</div>
  </div>
  <div class="metric-card amber">
    <div class="metric-label">目标达成时刻</div>
    <div class="metric-value">{goal_mid_text}<span class="metric-unit">{'' if goal_time_mid is None else '分钟'}</span></div>
    <div class="metric-sub">{'本次运动中首次达到设定目标热量' if goal_time_mid is not None else '本次运动未达到设定目标热量'}</div>
  </div>
  <div class="metric-card green">
    <div class="metric-label">平均耗能速率</div>
    <div class="metric-value">{(total_cal / max(t_flat[-1], 1e-6)):.2f}<span class="metric-unit">kcal/min</span></div>
    <div class="metric-sub">整段时间窗上的平均热量增长速度</div>
  </div>
</div>
""", unsafe_allow_html=True)

goal_analysis_text = (
    f"乐观达成时间：{goal_up_text}；"
    f"中心估计时间：{goal_mid_text}；"
    f"保守达成时间：{goal_low_text}。"
    if goal_achieved else
    "在当前整场运动结束时，累计热量仍低于目标热量，因此判定本次运动未达成设定目标。"
)

st.markdown(f"""
<div class="info-panel">
  核参数选择：l = {best_l:.2f}，σ_f = {best_sigma_f:.2f}，σ_n = {sigma_n:.2f}，留一交叉验证 RMSE = {cv_text}<br>
  年龄 = {age} 岁，静息心率 = {H_rest:.0f} bpm，理论最大心率 = {H_max:.0f} bpm，体能等级 = {fitness_level}，VO₂max = {VO2_max:.1f} mL/(kg·min)<br>
  速度峰值 = {float(np.max(mu_v)):.2f} km/h，心率峰值 = {float(np.max(H_mid)):.1f} bpm，平均心率 = {float(np.mean(H_mid)):.1f} bpm<br>
  热量区间（整场）≈ [{total_cal_low:.1f}, {total_cal_up:.1f}] kcal<br>
  目标分析：{goal_analysis_text}
</div>
""", unsafe_allow_html=True)
