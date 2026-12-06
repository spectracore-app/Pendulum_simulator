import io
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image
import streamlit as st

st.set_page_config(
    page_title="Time Period Simulator",
    page_icon="⏳",
    layout="wide",
)

st.title("⏳ Time Period Simulator")

# Sidebar controls
st.sidebar.header("Parameters")
g = st.sidebar.number_input("Gravity g (m/s²)", min_value=0.1, max_value=30.0, value=9.81, step=0.01)
L1 = st.sidebar.slider("Pendulum 1 Length L₁ (m)", min_value=0.2, max_value=5.0, value=1.0, step=0.1)
L2 = st.sidebar.slider("Pendulum 2 Length L₂ (m)", min_value=0.5, max_value=10.0, value=4.0, step=0.1)
duration = st.sidebar.slider("Animation Duration (s)", min_value=4, max_value=20, value=12, step=1)
fps = st.sidebar.select_slider("Frame Rate (FPS)", options=[15, 20, 30], value=20)

frames = int(fps * duration)


def calc_time_period(length, gravity):
    """Calculate time period using T = 2 * pi * sqrt(L / g)."""
    return 2.0 * np.pi * np.sqrt(length / gravity)


T1 = calc_time_period(L1, g)
T2 = calc_time_period(L2, g)


@st.cache_data(show_spinner=False)
def build_animation_gif(l1_val, l2_val, t1_val, t2_val, g_val, n_frames, fps_val):
    dt_f = 1.0 / fps_val
    max_swing = 0.25

    omega1 = 2.0 * np.pi / t1_val
    omega2 = 2.0 * np.pi / t2_val

    t_arr = np.arange(n_frames, dtype=float) * dt_f
    pos1 = max_swing * np.cos(omega1 * t_arr)
    pos2 = max_swing * np.cos(omega2 * t_arr)

    max_len = max(l1_val, l2_val, 4.0)
    y_min = -max_len - 0.8
    x_lim = max(4.5, l2_val + 1.2)

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=100)
    canvas = FigureCanvasAgg(fig)
    fig.patch.set_facecolor("#111827")
    ax.set_facecolor("#111827")
    ax.set_xlim(-x_lim, x_lim + 0.4)
    ax.set_ylim(y_min, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")

    x1_pivot, x2_pivot = -min(2.2, x_lim * 0.48), min(2.0, x_lim * 0.45)
    ax.plot([x1_pivot - 1.2, x2_pivot + 1.2], [0, 0], color="#9CA3AF", lw=6, solid_capstyle="round")
    ax.plot([x1_pivot, x2_pivot], [0, 0], "o", color="#F9FAFB", ms=7, zorder=5)

    (rope1,) = ax.plot([], [], color="#38BDF8", lw=3)
    (bob1,) = ax.plot([], [], "o", color="#38BDF8", ms=18, zorder=4)

    (rope2,) = ax.plot([], [], color="#F97316", lw=3)
    (bob2,) = ax.plot([], [], "o", color="#F97316", ms=18, zorder=4)

    ax.text(
        x1_pivot,
        0.35,
        f"Pendulum 1 (L₁)\nL = {l1_val:.1f} m | T = {t1_val:.2f} s",
        color="#38BDF8",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.text(
        x2_pivot,
        0.35,
        f"Pendulum 2 (L₂)\nL = {l2_val:.1f} m | T = {t2_val:.2f} s",
        color="#F97316",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
    )

    time_text = ax.text(0.0, y_min + 0.25, "", color="#F9FAFB", ha="center", fontsize=12, fontweight="bold")

    pil_frames = []
    try:
        for frame_idx in range(n_frames):
            t_now = frame_idx * dt_f
            x1 = x1_pivot + l1_val * np.sin(pos1[frame_idx])
            y1 = -l1_val * np.cos(pos1[frame_idx])
            rope1.set_data([x1_pivot, x1], [0, y1])
            bob1.set_data([x1], [y1])

            x2 = x2_pivot + l2_val * np.sin(pos2[frame_idx])
            y2 = -l2_val * np.cos(pos2[frame_idx])
            rope2.set_data([x2_pivot, x2], [0, y2])
            bob2.set_data([x2], [y2])

            time_text.set_text(f"Time: {t_now:.1f} s")

            canvas.draw()
            w, h = canvas.get_width_height()
            rgba_buf = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
            img = Image.fromarray(rgba_buf, mode="RGBA").convert("P", palette=Image.ADAPTIVE)
            pil_frames.append(img)
    finally:
        plt.close(fig)

    out_buf = io.BytesIO()
    duration_ms = int(1000 / fps_val)
    pil_frames[0].save(
        out_buf,
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )
    out_buf.seek(0)
    return out_buf.getvalue()


m1, m2, m3 = st.columns(3)
m1.metric("Pendulum 1 Period (T₁)", f"{T1:.2f} s")
m2.metric("Pendulum 2 Period (T₂)", f"{T2:.2f} s")
m3.metric("Period Ratio (T₂ / T₁)", f"{T2 / T1:.2f}×")

with st.spinner("Generating animation..."):
    gif_bytes = build_animation_gif(L1, L2, T1, T2, g, frames, fps)

st.image(gif_bytes, caption="Time Period Comparison Animation", use_container_width=True)

st.download_button(
    label="Download Animation (.gif)",
    data=gif_bytes,
    file_name=f"period_L1_{L1:.1f}_L2_{L2:.1f}.gif",
    mime="image/gif",
)
