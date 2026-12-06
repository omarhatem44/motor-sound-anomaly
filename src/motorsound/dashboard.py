"""Interactive dashboard: ``motorsound dashboard`` (or ``streamlit run`` this file).

Replays a recording window by window, at real-time speed or faster, and shows
what the detector sees: the live anomaly score against the threshold, the
score history with FAULT periods shaded, the latest waveform, the alarm
events, and which frequency bands moved the most.
"""

from __future__ import annotations

import io
import time

import altair as alt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

from motorsound.alert import State
from motorsound.audio import load_audio
from motorsound.config import Config
from motorsound.pipeline import Detector, train_detector_from_signals
from motorsound.synth import FAULTS, generate_clip, generate_transition_clip

SR = 16_000
WAVE_SECONDS = 5.0
OK, BAD, MUTED = "#2a9d8f", "#e63946", "#8d99ae"

st.set_page_config(page_title="Motor Sound Monitor", page_icon="⚙️", layout="wide")


# --------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Training a demo model on synthetic healthy motor sound ...")
def demo_detector() -> Detector:
    healthy = [generate_clip(10.0, SR, None, 0.0, seed=s) for s in range(60)]
    return train_detector_from_signals(healthy, Config(), seed=0)


@st.cache_data(show_spinner=False)
def demo_clip(fault: str, onset: float) -> np.ndarray:
    return generate_transition_clip(30.0, fault, onset_s=onset, ramp_s=6.0, seed=7)


def load_model(upload) -> Detector:
    if upload is None:
        return demo_detector()
    return Detector.load(io.BytesIO(upload.getvalue()))


def to_wav_bytes(y: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, y, SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# ------------------------------------------------------------------ widgets
def banner(state: State, ratio: float) -> str:
    color = BAD if state is State.FAULT else OK
    return (
        f"<div style='background:{color};color:white;border-radius:10px;padding:14px 22px;"
        f"display:flex;justify-content:space-between;align-items:center;font-family:sans-serif'>"
        "<span style='font-size:28px;font-weight:700;letter-spacing:1px'>"
        f"MOTOR: {state.value}</span>"
        f"<span style='font-size:22px'>{ratio:.2f}× threshold</span></div>"
    )


def score_bar(ratio: float, full_scale: float = 3.0) -> str:
    pct = min(ratio / full_scale, 1.0) * 100
    thr = 100 / full_scale
    color = BAD if ratio >= 1.0 else OK
    return (
        "<div style='font-family:sans-serif;font-size:13px;color:#555;margin:6px 0 2px'>"
        "Anomaly score (smoothed)</div>"
        "<div style='position:relative;height:16px;background:#e9ecef;border-radius:8px'>"
        f"<div style='width:{pct:.1f}%;height:100%;background:{color};border-radius:8px'></div>"
        f"<div style='position:absolute;left:{thr:.1f}%;top:-4px;width:2px;height:24px;"
        "background:#212529'></div></div>"
        f"<div style='position:relative;font-size:11px;color:#555;height:14px'>"
        f"<span style='position:absolute;left:{thr:.1f}%;transform:translateX(-50%)'>"
        "threshold</span>"
        "</div>"
    )


def fault_spans(df: pd.DataFrame) -> pd.DataFrame:
    """Contiguous FAULT periods as (start, end) rows, for shading."""
    spans, start = [], None
    for t, state in zip(df.time_s, df.state, strict=True):
        if state == "FAULT" and start is None:
            start = t
        elif state != "FAULT" and start is not None:
            spans.append((start, t))
            start = None
    if start is not None:
        spans.append((start, float(df.time_s.iloc[-1])))
    return pd.DataFrame(spans, columns=["start", "end"])


def history_chart(df: pd.DataFrame, t_end: float, on: float, off: float) -> alt.LayerChart:
    x_scale = alt.Scale(domain=[0, t_end], nice=False)
    shade = (
        alt.Chart(fault_spans(df))
        .mark_rect(color=BAD, opacity=0.15)
        .encode(x=alt.X("start:Q", scale=x_scale), x2="end:Q")
    )
    base = alt.Chart(df).encode(x=alt.X("time_s:Q", title="time (s)", scale=x_scale))
    y_top = max(1.5, float(df.ratio.max()) * 1.1)
    y_scale = alt.Scale(domain=[0, y_top], nice=False)
    raw = base.mark_line(color=MUTED, strokeWidth=1).encode(
        y=alt.Y("ratio:Q", title="score / threshold", scale=y_scale)
    )
    ema = base.mark_line(color="#264653", strokeWidth=2.5).encode(y="smoothed_ratio:Q")
    kinds = ["raise FAULT", "clear FAULT"]
    rules = (
        alt.Chart(pd.DataFrame({"y": [on, off], "kind": kinds}))
        .mark_rule(strokeDash=[5, 4])
        .encode(
            y="y:Q",
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(domain=kinds, range=[BAD, OK]),
                title=None,
                legend=alt.Legend(orient="top", direction="horizontal"),
            ),
        )
    )
    return (shade + raw + ema + rules).properties(height=220)


def waveform_chart(y: np.ndarray, t_now: float, peak: float) -> alt.Chart:
    start = max(0.0, t_now - WAVE_SECONDS)
    seg = y[int(start * SR) : int(t_now * SR)]
    if len(seg) == 0:
        seg = np.zeros(SR // 10)
    # Min/max envelope per 10 ms keeps the chart light without hiding peaks.
    step = SR // 100
    n = len(seg) // step or 1
    blocks = seg[: n * step].reshape(n, -1) if len(seg) >= step else seg.reshape(1, -1)
    df = pd.DataFrame(
        {"t": start + np.arange(len(blocks)) * step / SR, "lo": blocks.min(1), "hi": blocks.max(1)}
    )
    return (
        alt.Chart(df)
        .mark_area(color="#457b9d", opacity=0.8)
        .encode(
            x=alt.X("t:Q", title="time (s)", scale=alt.Scale(domain=[start, start + WAVE_SECONDS])),
            y=alt.Y("lo:Q", title="amplitude", scale=alt.Scale(domain=[-peak, peak])),
            y2="hi:Q",
        )
        .properties(height=160)
    )


def explain(det: Detector, window: np.ndarray, k: int = 4) -> pd.DataFrame:
    x = det.extractor.transform(window[None, :])
    centers = det.extractor.mel_band_centers_hz
    rows = []
    for name, z in det.model.top_deviations(x, k=k):
        if name.startswith("mel_"):
            label = f"mel band ~{centers[int(name[4:])]:.0f} Hz"
        else:
            label = {"rms_db": "loudness (RMS)", "centroid_khz": "brightness (centroid)"}.get(
                name, name
            )
        rows.append(
            {
                "feature": label,
                "z-score": round(z, 2),
                "direction": "louder" if z > 0 else "quieter",
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- page
st.title("⚙️ Motor Sound Monitor")
st.caption(
    "Unsupervised fault detection: the model only ever heard a *healthy* motor. "
    "Anything that sounds different enough raises an alarm."
)

with st.sidebar:
    st.header("1 · Model")
    model_file = st.file_uploader(
        "Trained model (.npz)", type=["npz"], help="Leave empty for the demo model"
    )
    st.header("2 · Audio")
    source = st.radio(
        "Source", ["Demo: motor develops a fault", "Demo: healthy motor", "Upload a recording"]
    )
    fault, onset, upload = FAULTS[0], 12.0, None
    if source.startswith("Demo: motor"):
        fault = st.selectbox("Fault type", FAULTS)
        onset = st.slider("Fault starts at (s)", 3.0, 24.0, 12.0, 1.0)
    elif source.startswith("Upload"):
        upload = st.file_uploader("Recording", type=["wav", "flac", "ogg"])
    st.header("3 · Playback")
    speed = st.select_slider("Speed", options=[1, 2, 4, 8, "instant"], value=4)
    go = st.button("▶ Run", type="primary", width="stretch")

det = load_model(model_file)
if source.startswith("Upload"):
    if upload is None:
        st.info("Upload a recording in the sidebar, then press **Run**.")
        st.stop()
    y = load_audio(io.BytesIO(upload.getvalue()), SR, det.cfg.audio.channel)
elif source.startswith("Demo: healthy"):
    y = generate_clip(30.0, SR, None, 0.0, seed=123)
else:
    y = demo_clip(fault, onset)

results = det.run(y)
hop = det.cfg.audio.hop_s
win = det.cfg.audio.window_s
t_end = len(y) / SR
wave_peak = float(np.max(np.abs(y))) * 1.05 or 1.0
df_all = pd.DataFrame([{**r.__dict__, "state": r.state.value} for r in results])
df_all["time_s"] += win  # plot each decision at the moment it becomes available

st.audio(to_wav_bytes(y), format="audio/wav")
banner_slot = st.empty()
bar_slot = st.empty()
kpi = st.columns(4)
kpi_slots = [c.empty() for c in kpi]
left, right = st.columns([3, 2])
with left:
    st.markdown("**Score history**")
    hist_slot = st.empty()
with right:
    st.markdown(f"**Waveform (last {WAVE_SECONDS:.0f} s)**")
    wave_slot = st.empty()
lower_l, lower_r = st.columns(2)
with lower_l:
    st.markdown("**Alarm events**")
    events_slot = st.empty()
with lower_r:
    st.markdown("**What changed most in the latest window**")
    explain_slot = st.empty()


def render(i: int) -> None:
    r = results[i]
    t_now = min(r.time_s + win, t_end)
    banner_slot.markdown(banner(r.state, r.smoothed_ratio), unsafe_allow_html=True)
    bar_slot.markdown(score_bar(r.smoothed_ratio), unsafe_allow_html=True)
    first_fault = next((x.time_s for x in results[: i + 1] if x.state is State.FAULT), None)
    kpi_slots[0].metric("Score (raw)", f"{r.ratio:.2f}× thr")
    kpi_slots[1].metric("Threshold (raw score)", f"{det.model.threshold:.2f}")
    kpi_slots[2].metric("State", r.state.value)
    kpi_slots[3].metric(
        "First alarm at", "—" if first_fault is None else f"{first_fault + win:.1f} s"
    )
    hist_slot.altair_chart(
        history_chart(df_all.iloc[: i + 1], t_end, det.cfg.alert.on_ratio, det.cfg.alert.off_ratio),
        width="stretch",
    )
    wave_slot.altair_chart(waveform_chart(y, t_now, wave_peak), width="stretch")
    ev = [
        {
            "time (s)": round(x.time_s + win, 1),
            "state": x.state.value,
            "smoothed": round(x.smoothed_ratio, 2),
        }
        for x in results[: i + 1]
        if x.changed
    ]
    events_slot.dataframe(
        pd.DataFrame(ev) if ev else pd.DataFrame({"info": ["no alarms yet"]}),
        hide_index=True,
        width="stretch",
    )
    start = int(r.time_s * SR)
    explain_slot.dataframe(
        explain(det, y[start : start + int(win * SR)]), hide_index=True, width="stretch"
    )


if go and speed != "instant":
    for i in range(len(results)):
        tic = time.perf_counter()
        render(i)
        time.sleep(max(0.0, hop / float(speed) - (time.perf_counter() - tic)))
else:
    render(len(results) - 1)

with st.expander("How it works"):
    st.markdown(
        f"""
1. **Audio** is resampled to {det.cfg.audio.sample_rate} Hz mono and cut into
   {win:g} s windows every {hop:g} s.
2. **Features** per window: {det.cfg.features.n_mels} log-mel band energies, RMS loudness,
   spectral centroid.
3. **Healthy-sound model**: a Gaussian per feature, fitted on healthy audio only.
   Score = RMS of the z-scores. Threshold = {det.cfg.model.threshold_quantile:.0%} quantile of
   held-out healthy scores × {det.cfg.model.threshold_margin:g}.
4. **Alert**: EMA smoothing (α = {det.cfg.alert.ema_alpha:g}) and hysteresis: FAULT above
   {det.cfg.alert.on_ratio:g}× threshold, back to NORMAL below {det.cfg.alert.off_ratio:g}×,
   each for {det.cfg.alert.min_consecutive} windows in a row.
"""
    )
