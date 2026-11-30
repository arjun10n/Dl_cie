import os
import tempfile
import time
from datetime import datetime

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
import torch

from models.architectures import AudioSpectrogramCNN, VideoDeepfakeDetector
from models.gradcam import GradCAM
from utils.audio_processor import audio_to_mel_chunks, extract_audio_from_video
from utils.video_processor import VAL_TRANSFORMS, _detect_face_box, extract_face_frames

# ---------------- Page Configuration ----------------
st.set_page_config(
    page_title="DEEPGUARD // AI Media Truthsayer",
    page_icon="🏜️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------- Full-Width, No-Sidebar, Large-Font Dune CSS ----------------
st.markdown("""
<style>
    /* Completely remove the left sidebar and its toggle arrow */
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }

    /* Full-width widescreen container */
    .block-container {
        max-width: 95% !important;
        padding-top: 1.5rem !important;
        padding-left: 2.2rem !important;
        padding-right: 2.2rem !important;
        padding-bottom: 3rem !important;
    }

    /* Increase global base font size across the entire app */
    html, body, [class*="css"] {
        font-size: 18px !important;
    }
    p, li, label, .stMarkdown, .stCaption {
        font-size: 1.06rem !important;
        line-height: 1.55 !important;
    }

    /* Monumental Dune Hero Header */
    .dune-hero {
        background: radial-gradient(circle at 88% 18%, rgba(217, 155, 82, 0.22), transparent 48%),
                    linear-gradient(135deg, #181411 0%, #241D17 60%, #161310 100%);
        border: 1px solid rgba(217, 155, 82, 0.42);
        border-radius: 18px;
        padding: 2.4rem 2.8rem;
        margin-bottom: 1.8rem;
        box-shadow: 0 18px 45px rgba(0, 0, 0, 0.55);
    }
    .dune-kicker {
        font-family: monospace;
        font-size: 0.92rem;
        letter-spacing: 0.22em;
        text-transform: uppercase;
        color: #D99B52;
        margin-bottom: 0.5rem;
        font-weight: 700;
    }
    .dune-title {
        font-size: 3rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        background: linear-gradient(90deg, #F5EFE6 0%, #E6B87D 55%, #D99B52 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 0.65rem 0;
        line-height: 1.15;
    }
    .dune-sub {
        color: #CFC6BA;
        font-size: 1.16rem;
        max-width: 920px;
        margin-bottom: 1.35rem;
        line-height: 1.55;
    }
    .dune-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .spice-pill {
        background: rgba(217, 155, 82, 0.14);
        color: #F4CFA0;
        border: 1px solid rgba(217, 155, 82, 0.4);
        padding: 0.42rem 1rem;
        border-radius: 7px;
        font-size: 0.88rem;
        font-family: monospace;
        letter-spacing: 0.06em;
        font-weight: 700;
    }
    .ibad-pill {
        background: rgba(56, 189, 248, 0.14);
        color: #7DD3FC;
        border: 1px solid rgba(56, 189, 248, 0.42);
        padding: 0.42rem 1rem;
        border-radius: 7px;
        font-size: 0.88rem;
        font-family: monospace;
        letter-spacing: 0.06em;
        font-weight: 700;
    }

    /* Larger Tabs */
    button[data-baseweb="tab"] {
        font-size: 1.16rem !important;
        font-weight: 700 !important;
        padding: 0.85rem 1.5rem !important;
        letter-spacing: 0.02em;
    }

    /* Large Command-Center File Uploader */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #181411 !important;
        border: 2px dashed rgba(217, 155, 82, 0.5) !important;
        border-radius: 16px !important;
        padding: 2.5rem 2rem !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #D99B52 !important;
        background-color: #211B16 !important;
    }

    /* Larger Buttons */
    .stButton > button, .stDownloadButton > button {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        padding: 0.6rem 1.3rem !important;
        border-radius: 10px !important;
    }

    /* Verdict Banners */
    .verdict-card {
        padding: 1.8rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.35rem;
    }
    .verdict-truth {
        background: linear-gradient(135deg, rgba(14, 116, 144, 0.24), rgba(24, 20, 17, 0.92));
        border: 1px solid rgba(56, 189, 248, 0.58);
        border-left: 8px solid #38BDF8;
    }
    .verdict-deception {
        background: linear-gradient(135deg, rgba(185, 28, 28, 0.26), rgba(24, 20, 17, 0.94));
        border: 1px solid rgba(239, 68, 68, 0.58);
        border-left: 8px solid #EF4444;
    }
    .verdict-tag {
        display: inline-block;
        font-family: monospace;
        font-size: 0.88rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        padding: 0.3rem 0.8rem;
        border-radius: 6px;
        margin-bottom: 0.6rem;
    }
    .tag-truth {
        background: rgba(56, 189, 248, 0.22);
        color: #7DD3FC;
    }
    .tag-deception {
        background: rgba(239, 68, 68, 0.26);
        color: #FCA5A5;
    }
    .verdict-heading {
        font-size: 1.95rem;
        font-weight: 800;
        color: #F5EFE6;
        margin-bottom: 0.4rem;
    }
    .verdict-body {
        font-size: 1.12rem;
        color: #E2DBD0;
        line-height: 1.5;
    }

    /* Larger Metric Tiles */
    div[data-testid="stMetric"] {
        background-color: #1A1612;
        border: 1px solid rgba(217, 155, 82, 0.28);
        padding: 1.25rem 1.4rem;
        border-radius: 14px;
    }
    div[data-testid="stMetricValue"] {
        font-size: 2rem !important;
        font-weight: 800 !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 1rem !important;
    }
</style>
""", unsafe_allow_html=True)

if "scan_history" not in st.session_state:
    st.session_state.scan_history = []


@st.cache_resource
def load_models():
    device = torch.device("cpu")
    v_model = VideoDeepfakeDetector(pretrained=False).to(device)
    a_model = AudioSpectrogramCNN().to(device)

    v_weights = os.path.join("weights", "video_efficientnet_b0.pth")
    a_weights = os.path.join("weights", "audio_mel_cnn.pth")

    v_loaded, a_loaded = False, False
    if os.path.exists(v_weights):
        v_model.load_state_dict(torch.load(v_weights, map_location=device))
        v_loaded = True
    if os.path.exists(a_weights):
        a_model.load_state_dict(torch.load(a_weights, map_location=device))
        a_loaded = True

    v_model.eval()
    a_model.eval()
    gradcam = GradCAM(v_model, v_model.backbone.features[-1])
    return v_model, a_model, gradcam, v_loaded, a_loaded


v_model, a_model, gradcam, v_loaded, a_loaded = load_models()


def has_voice_activity(audio_path: str, min_rms: float = 0.005) -> bool:
    """Checks RMS signal energy so muted/silent clips aren't misclassified."""
    try:
        y, _ = sf.read(audio_path)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if len(y) == 0:
            return False
        rms = float(np.sqrt(np.mean(np.square(y))))
        return rms >= min_rms
    except Exception:
        return True


def analyze_single_image(image_bytes: bytes):
    arr = np.frombuffer(image_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h_img, w_img, _ = rgb.shape

    box = _detect_face_box(rgb, gray)
    if box is not None:
        x, y, w, h = box
        pad_w, pad_h = int(0.2 * w), int(0.2 * h)
        face_crop = rgb[max(0, y - pad_h):min(h_img, y + h + pad_h),
                        max(0, x - pad_w):min(w_img, x + w + pad_w)]
    else:
        side = min(h_img, w_img)
        face_crop = rgb[(h_img - side)//2:(h_img + side)//2,
                        (w_img - side)//2:(w_img + side)//2]

    face_resized = cv2.resize(face_crop, (224, 224))
    tensor = VAL_TRANSFORMS(face_resized).unsqueeze(0)
    with torch.no_grad():
        prob = float(torch.sigmoid(v_model(tensor).squeeze()).item())
    overlay = gradcam.generate(tensor, face_resized)
    return prob, face_resized, overlay


def plot_dune_spectrogram(log_mel_img):
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    fig.patch.set_facecolor("#1A1612")
    ax.set_facecolor("#1A1612")

    img = ax.imshow(log_mel_img, aspect="auto", origin="lower", cmap="inferno")
    ax.set_ylabel("Mel Frequency Band", color="#E2DBD0", fontsize=10.5)
    ax.set_xlabel("Time Frames (STFT)", color="#E2DBD0", fontsize=10.5)
    ax.tick_params(colors="#B8ADA0", labelsize=9.5)
    for spine in ax.spines.values():
        spine.set_edgecolor("#3A2F25")

    cbar = plt.colorbar(img, ax=ax, format="%+2.0f dB")
    cbar.ax.yaxis.set_tick_params(color="#B8ADA0", labelsize=9.5)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#B8ADA0")
    cbar.outline.set_edgecolor("#3A2F25")
    plt.tight_layout()
    return fig


# ---------------- Full-Width Hero Banner ----------------
v_status_text = "VISION: EFFICIENTNET-B0 TRAINED" if v_loaded else "VISION: DEMO MODE"
a_status_text = "VOICE: MEL-CNN TRAINED" if a_loaded else "VOICE: DEMO MODE"

st.markdown(f"""
<div class="dune-hero">
    <div class="dune-kicker">MULTIMODAL MEDIA VERIFICATION SYSTEM // PROJECT TRUTHSAYER</div>
    <div class="dune-title">DEEPGUARD — AI REALITY &amp; DEEPFAKE DETECTOR</div>
    <div class="dune-sub">
        Separating authentic human expression from synthetic deception. Upload any video, portrait, or voice recording
        to inspect facial skin texture, vocal harmonics, and neural attention heatmaps.
    </div>
    <div class="dune-pills">
        <span class="ibad-pill">● {v_status_text}</span>
        <span class="ibad-pill">● {a_status_text}</span>
        <span class="spice-pill">GRAD-CAM EXPLAINABILITY</span>
        <span class="spice-pill">SCANS COMPLETED: {len(st.session_state.scan_history)}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------- Top Calibration Bar ----------------
with st.expander("⚙️ Model Calibration & Sensitivity Settings", expanded=False):
    c_set1, c_set2, c_set3 = st.columns(3, gap="large")
    with c_set1:
        fusion_alpha = st.slider(
            "Visual vs. Voice Balance (α)",
            0.0, 1.0, 0.60, 0.05,
            help="Higher = rely more on face visuals; Lower = rely more on voice patterns.",
        )
    with c_set2:
        num_frames = st.slider(
            "Video Frames Scanned",
            4, 16, 8, 2,
            help="Number of snapshots evaluated across the video timeline.",
        )
    with c_set3:
        threshold = st.slider(
            "Deception Alert Threshold",
            0.10, 0.90, 0.50, 0.05,
            help="Scores above this threshold flag media as AI-generated.",
        )

tab_check, tab_live, tab_history, tab_learn = st.tabs([
    "🔍  Media Scanner",
    "🎙️  Live Mic & Camera Check",
    "📊  Scan History & Report",
    "🎓  How It Works (Viva Guide)",
])

# ==============================================================================
# TAB 1: MEDIA SCANNER
# ==============================================================================
with tab_check:
    uploaded_file = st.file_uploader(
        "Upload a Video (.mp4, .mov, .avi), Voice Recording (.wav, .mp3), or Photo (.jpg, .png)",
        type=["mp4", "mov", "avi", "wav", "mp3", "jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        t_start = time.perf_counter()
        suffix = os.path.splitext(uploaded_file.name)[1].lower()
        raw_bytes = uploaded_file.read()

        is_image = suffix in [".jpg", ".jpeg", ".png"]
        is_video = suffix in [".mp4", ".mov", ".avi"]
        is_audio = suffix in [".wav", ".mp3"]

        col_preview, col_result = st.columns([1.05, 1.35], gap="large")

        with col_preview:
            st.subheader("Source Media")
            if is_image:
                st.image(raw_bytes, use_container_width=True)
            elif is_video:
                st.video(raw_bytes)
            else:
                st.audio(raw_bytes)

        v_prob, a_prob = None, None
        cam_overlays, frame_probs, chunk_probs = [], [], []
        log_mel_img = None
        silent_audio_flag = False

        with st.spinner("Scanning facial textures and acoustic harmonics..."):
            if is_image:
                v_prob, orig_face, overlay = analyze_single_image(raw_bytes)
                cam_overlays.append((0, v_prob, orig_face, overlay))
                explanation = "Evaluated facial skin texture, edge blending, and lighting consistency."
            else:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(raw_bytes)
                    media_path = tmp.name

                if is_video:
                    tensors, raw_faces = extract_face_frames(media_path, num_frames=num_frames)
                    if tensors:
                        batch = torch.stack(tensors)
                        with torch.no_grad():
                            probs = torch.sigmoid(v_model(batch).squeeze(1)).numpy()
                        frame_probs = probs.tolist()
                        v_prob = float(np.mean(probs))
                        for idx in np.argsort(probs)[::-1][:2]:
                            ov = gradcam.generate(tensors[idx].unsqueeze(0), raw_faces[idx])
                            cam_overlays.append((idx, float(probs[idx]), raw_faces[idx], ov))

                audio_path = extract_audio_from_video(media_path) if is_video else media_path
                if audio_path:
                    if not has_voice_activity(audio_path):
                        silent_audio_flag = True
                    else:
                        mel_batch, log_mel_img = audio_to_mel_chunks(audio_path)
                        if mel_batch is not None:
                            with torch.no_grad():
                                a_probs = torch.sigmoid(a_model(mel_batch).squeeze(1)).numpy()
                                chunk_probs = a_probs.tolist()
                                a_prob = float(np.mean(a_probs))
                    if is_video and os.path.exists(audio_path):
                        os.remove(audio_path)

                if os.path.exists(media_path):
                    os.remove(media_path)

        # Combine Scores
        if v_prob is not None and a_prob is not None:
            final_prob = fusion_alpha * v_prob + (1.0 - fusion_alpha) * a_prob
            explanation = "Combined verdict from both face visuals and voice audio frequencies."
        elif v_prob is not None:
            final_prob = v_prob
            if not is_image:
                explanation = "Analyzed face visuals only (no audible speech found in audio track)."
        elif a_prob is not None:
            final_prob = a_prob
            explanation = "Analyzed voice frequencies across 2-second speech windows."
        else:
            if silent_audio_flag:
                st.warning("⚠️ No speech detected in this audio file (recording is silent). Please upload a clip with audible voice.")
            else:
                st.error("Unable to read frames or audio from this file.")
            st.stop()

        latency_ms = int((time.perf_counter() - t_start) * 1000)
        is_fake = final_prob >= threshold

        log_key = f"{uploaded_file.name}_{len(raw_bytes)}_{round(final_prob, 3)}"
        if not st.session_state.scan_history or st.session_state.scan_history[-1]["_key"] != log_key:
            st.session_state.scan_history.append({
                "_key": log_key,
                "Time": datetime.now().strftime("%H:%M:%S"),
                "File": uploaded_file.name,
                "Media": "Photo" if is_image else ("Video" if is_video else "Audio"),
                "Face AI %": f"{v_prob*100:.1f}%" if v_prob is not None else "—",
                "Voice AI %": f"{a_prob*100:.1f}%" if a_prob is not None else "—",
                "AI Risk": f"{final_prob*100:.1f}%",
                "Verdict": "AI-Generated" if is_fake else "Authentic",
                "Speed": f"{latency_ms} ms",
            })

        with col_result:
            st.subheader("Truthsayer Verdict")
            if is_fake:
                st.markdown(f"""
                <div class="verdict-card verdict-deception">
                    <span class="verdict-tag tag-deception">⚠️ SYNTHETIC DECEPTION DETECTED</span>
                    <div class="verdict-heading">Likely AI-Generated Media</div>
                    <div class="verdict-body">
                        Synthetic manipulation signatures detected (<b>{final_prob*100:.1f}% AI probability</b>). {explanation}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="verdict-card verdict-truth">
                    <span class="verdict-tag tag-truth">✦ AUTHENTIC HUMAN MEDIA</span>
                    <div class="verdict-heading">Likely Real (Verified Authentic)</div>
                    <div class="verdict-body">
                        Natural patterns confirmed (<b>{(1-final_prob)*100:.1f}% real confidence</b>). {explanation}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Overall AI Risk", f"{final_prob*100:.1f}%", "High Risk" if is_fake else "Authentic", delta_color="inverse")
            m2.metric("Face Analysis", f"{v_prob*100:.1f}% AI" if v_prob is not None else "N/A")
            m3.metric("Voice Analysis", f"{a_prob*100:.1f}% AI" if a_prob is not None else "N/A")
            m4.metric("Scan Time", f"{latency_ms} ms")

            if frame_probs:
                st.markdown("**Video Frame-by-Frame AI Risk**")
                st.line_chart({"AI Risk": frame_probs}, height=190, color="#D99B52")
            if chunk_probs:
                st.markdown("**Voice 2-Second Segment AI Risk**")
                labels = [f"{i*2}-{(i+1)*2}s" for i in range(len(chunk_probs))]
                st.bar_chart(pd.DataFrame({"AI Risk": chunk_probs}, index=labels), height=190, color="#D99B52")

        # Explainable AI Section
        st.markdown("---")
        st.subheader("🔬 Visual & Acoustic Evidence (Explainable AI)")
        ev1, ev2 = st.columns(2, gap="large")

        with ev1:
            st.markdown("**1. Spatial Grad-CAM Attention Heatmap**")
            st.caption("Highlighted regions reveal the exact facial features driving the neural network's decision.")
            if cam_overlays:
                for idx, p, orig, overlay in cam_overlays:
                    c1, c2 = st.columns(2)
                    c1.image(orig, caption=f"Detected Face #{idx+1}", use_container_width=True)
                    c2.image(overlay, caption=f"Grad-CAM Focus ({p*100:.1f}% AI)", use_container_width=True)
            else:
                st.info("Upload a video or portrait photo to inspect facial heatmaps.")

        with ev2:
            st.markdown("**2. Acoustic Log-Mel Frequency Spectrogram**")
            st.caption("Maps vocal pitch and overtones over time to reveal robotic vocoder artifacts.")
            if log_mel_img is not None:
                fig = plot_dune_spectrogram(log_mel_img)
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("No audible speech stream found in this file.")

        # Robustness Lab
        if is_image or is_audio:
            st.markdown("---")
            with st.expander("🧪 Robustness Stress-Test: Simulate Social Media Compression & Noise"):
                st.write("Test whether the model stays accurate even after heavy compression or background static:")
                if is_image:
                    quality = st.slider("JPEG Compression Quality (Lower = heavier compression)", 10, 95, 35)
                    arr = np.frombuffer(raw_bytes, np.uint8)
                    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    _, enc = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
                    comp_prob, _, _ = analyze_single_image(enc.tobytes())
                    st.write(f"**Original Image AI Risk:** `{v_prob*100:.1f}%`  →  **Compressed AI Risk:** `{comp_prob*100:.1f}%`")
                elif is_audio:
                    noise_lvl = st.slider("Background Static Noise Level", 0.001, 0.05, 0.01, step=0.002)
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as t_in:
                        t_in.write(raw_bytes)
                        in_p = t_in.name
                    data, sr = sf.read(in_p)
                    os.remove(in_p)
                    noisy = data + np.random.normal(0, noise_lvl, data.shape)
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as t_out:
                        sf.write(t_out.name, noisy, sr)
                        noisy_p = t_out.name
                    nbatch, _ = audio_to_mel_chunks(noisy_p)
                    os.remove(noisy_p)
                    if nbatch is not None:
                        with torch.no_grad():
                            n_prob = float(torch.sigmoid(a_model(nbatch).squeeze(1)).mean().item())
                        st.write(f"**Clean Voice AI Risk:** `{a_prob*100:.1f}%`  →  **Noisy Voice AI Risk:** `{n_prob*100:.1f}%`")

# ==============================================================================
# TAB 2: LIVE MIC & CAMERA VERIFIER
# ==============================================================================
with tab_live:
    st.subheader("🎙️ Live Hardware Authenticity Check")
    st.write("Record your voice or capture a webcam snapshot to verify real-time detection accuracy.")

    live_c1, live_c2 = st.columns(2, gap="large")

    with live_c1:
        st.markdown("### 1. Live Microphone Voice Check")
        mic_audio = st.audio_input("Record 3–5 seconds of your voice")
        if mic_audio is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_mic:
                tmp_mic.write(mic_audio.read())
                mic_path = tmp_mic.name

            if not has_voice_activity(mic_path):
                os.remove(mic_path)
                st.warning("⚠️ No speech detected (recording is silent or microphone is muted). Please speak clearly and try again.")
            else:
                mel_b, _ = audio_to_mel_chunks(mic_path)
                os.remove(mic_path)
                if mel_b is not None:
                    with torch.no_grad():
                        mic_prob = float(torch.sigmoid(a_model(mel_b).squeeze(1)).mean().item())
                    if mic_prob >= threshold:
                        st.error(f"🚨 Flagged as AI ({mic_prob*100:.1f}% AI risk)")
                    else:
                        st.success(f"✅ Verified Real Human Voice ({(1-mic_prob)*100:.1f}% real confidence)")

    with live_c2:
        st.markdown("### 2. Live Webcam Face Check")
        cam_photo = st.camera_input("Take a snapshot to test facial authenticity")
        if cam_photo is not None:
            cam_prob, face_img, cam_ov = analyze_single_image(cam_photo.getvalue())
            if cam_prob >= threshold:
                st.error(f"🚨 Flagged as Synthetic ({cam_prob*100:.1f}% AI risk)")
            else:
                st.success(f"✅ Verified Real Face ({(1-cam_prob)*100:.1f}% real confidence)")
            st.image([face_img, cam_ov], caption=["Detected Face ROI", "Grad-CAM Focus"], width=240)

# ==============================================================================
# TAB 3: SCAN HISTORY & REPORT
# ==============================================================================
with tab_history:
    st.subheader("📊 Session Audit Logs & Export")
    if st.session_state.scan_history:
        df_hist = pd.DataFrame(st.session_state.scan_history).drop(columns=["_key"])
        st.dataframe(df_hist, use_container_width=True, hide_index=True)

        csv_bytes = df_hist.to_csv(index=False).encode("utf-8")
        c_dl, c_clr = st.columns([1, 4])
        c_dl.download_button("⬇️ Download CSV Forensic Report", csv_bytes, "deepguard_report.csv", "text/csv")
        if c_clr.button("🗑️ Clear Logs"):
            st.session_state.scan_history = []
            st.rerun()
    else:
        st.info("No files scanned yet. Upload a video, photo, or voice note in the **Media Scanner** tab to log results.")

# ==============================================================================
# TAB 4: VIVA & ARCHITECTURE GUIDE
# ==============================================================================
with tab_learn:
    st.header("🎓 Deep Learning Architecture & Viva Reference")
    st.markdown("""
    ### 1. Spatial Stream — EfficientNet-B0 (Video & Photos)
    * **Compound Scaling:** Balances network depth ($d$), channel width ($w$), and resolution ($r$) simultaneously (~4.0M parameters) for rapid CPU inference.
    * **Face ROI Cropping:** Extracts faces with a 20% border margin to capture jawline and hairline blending artifacts.

    ### 2. Acoustic Stream — Log-Mel Spectrogram + 2D CNN (Voice)
    * **Voice Activity Detection (RMS Gate):** Filters out silent or muted recordings before spectral normalization.
    * **2-Second Windowing + STFT:** Splits `16 kHz` mono speech into 2-second clips, applies Short-Time Fourier Transform, maps frequencies to the perceptual Mel scale, and converts power to decibels (`dB`).
    * **2D Convolutional Filters:** Detect unnatural high-frequency phase gaps and vocoder artifacts invisible to the human ear.

    ### 3. Multimodal Late Decision Fusion
    * **Equation:** $P_{\\text{final}} = \\alpha P_{\\text{video}} + (1 - \\alpha) P_{\\text{audio}}$
    * Decouples visual and acoustic training while gracefully supporting single-modality files.

    ### 4. Explainable AI — Grad-CAM
    * **Equation:** $\\alpha_k = \\frac{1}{Z}\\sum_i\\sum_j \\frac{\\partial y}{\\partial A_{ij}^k}, \\quad L_{\\text{Grad-CAM}} = \\text{ReLU}(\\sum_k \\alpha_k A^k)$
    * Projects gradients from the final convolutional layer (`backbone.features[-1]`) back onto the face crop to highlight manipulated regions.
    """)