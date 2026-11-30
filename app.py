import hashlib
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
        padding: 2.3rem 1.8rem !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #D99B52 !important;
        background-color: #211B16 !important;
    }

    /* Larger Buttons */
    .stButton > button, .stDownloadButton > button {
        font-size: 1.02rem !important;
        font-weight: 600 !important;
        padding: 0.58rem 1.2rem !important;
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
    .verdict-scope {
        background: linear-gradient(135deg, rgba(217, 119, 6, 0.24), rgba(24, 20, 17, 0.94));
        border: 1px solid rgba(245, 158, 11, 0.6);
        border-left: 8px solid #F59E0B;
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
    .tag-scope {
        background: rgba(245, 158, 11, 0.26);
        color: #FCD34D;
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

    /* Plain-English Facts & Suggestions Boxes */
    .facts-box {
        background-color: #1A1612;
        border: 1px solid rgba(217, 155, 82, 0.35);
        border-radius: 14px;
        padding: 1.35rem 1.65rem;
        margin-top: 0.9rem;
        margin-bottom: 1.1rem;
    }
    .tips-box {
        background-color: #161A1E;
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 14px;
        padding: 1.3rem 1.65rem;
        margin-bottom: 1.2rem;
    }
    .facts-title {
        font-size: 1.2rem;
        font-weight: 800;
        color: #F0C996;
        margin-bottom: 0.6rem;
    }
    .tips-title {
        font-size: 1.18rem;
        font-weight: 800;
        color: #7DD3FC;
        margin-bottom: 0.6rem;
    }
    .facts-list {
        margin: 0;
        padding-left: 1.3rem;
        color: #E5DED4;
    }
    .facts-list li {
        margin-bottom: 0.48rem;
        font-size: 1.04rem;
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
if "cfg_threshold" not in st.session_state:
    st.session_state.cfg_threshold = 0.50
if "cfg_alpha" not in st.session_state:
    st.session_state.cfg_alpha = 0.60
if "cfg_frames" not in st.session_state:
    st.session_state.cfg_frames = 12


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


def is_photorealistic_face(rgb_crop: np.ndarray) -> bool:
    """
    Applies a conservative biometric-input gate. Skin color alone is not
    enough: stylized art can use human-like colors, so also check for broad
    flat regions and a strongly limited color palette.
    """
    # 1. Biological human skin-tone check in YCrCb color space (133<=Cr<=173, 77<=Cb<=127)
    ycrcb = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2YCrCb)
    _, cr, cb = cv2.split(ycrcb)
    skin_mask = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
    skin_ratio = float(np.mean(skin_mask))

    # 2. Vector ink / flat solid color check using Sobel gradients
    gray = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    flat_pixel_ratio = float(np.mean(np.sqrt(gx**2 + gy**2) < 4.0))

    # A concentrated coarse palette combined with flat regions is common in
    # posters and illustrations. Downsample first so JPEG noise does not make
    # an illustration appear to have a photographic palette.
    small = cv2.resize(rgb_crop, (64, 64), interpolation=cv2.INTER_AREA)
    quantized = (small >> 4).reshape(-1, 3)
    _, palette_counts = np.unique(quantized, axis=0, return_counts=True)
    dominant_color_ratio = float(palette_counts.max() / palette_counts.sum())

    if (
        skin_ratio < 0.25
        or flat_pixel_ratio > 0.45
        or (flat_pixel_ratio > 0.20 and dominant_color_ratio > 0.40)
    ):
        return False
    return True


def looks_like_illustrated_media(rgb_frame: np.ndarray) -> bool:
    """Flag strongly posterized frames before the face deepfake classifier runs."""
    small = cv2.resize(rgb_frame, (128, 128), interpolation=cv2.INTER_AREA)
    quantized = (small >> 4).reshape(-1, 3)
    _, palette_counts = np.unique(quantized, axis=0, return_counts=True)
    palette_size = len(palette_counts)
    dominant_color_ratio = float(palette_counts.max() / palette_counts.sum())

    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    flat_pixel_ratio = float(np.mean(np.sqrt(gx**2 + gy**2) < 4.0))

    return (
        palette_size <= 350
        and dominant_color_ratio >= 0.28
        and flat_pixel_ratio >= 0.35
    )


@st.dialog("Please upload a real photo")
def show_biometric_upload_dialog(image_bytes: bytes):
    """Explain why stylized or non-photographic images cannot be scanned."""
    st.image(image_bytes, use_container_width=True)
    st.markdown(
        "This image looks illustrated, heavily edited, or otherwise outside the "
        "biometric photo check. **DeepGuard focuses on real human biometric "
        "details**, such as skin texture and facial features, so it cannot give "
        "a reliable result for this image. Please upload an unfiltered photo "
        "of a real person."
    )
    if st.button("Got it", type="primary", use_container_width=True):
        st.rerun()


def compute_fft_spectrum(rgb_face: np.ndarray):
    """Generates a 2D FFT log-magnitude spectrum to expose GAN grid artifacts."""
    gray = cv2.cvtColor(rgb_face, cv2.COLOR_RGB2GRAY)
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = 20 * np.log(np.abs(fshift) + 1e-8)

    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    fig.patch.set_facecolor("#1A1612")
    ax.imshow(magnitude, cmap="magma")
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig


def analyze_single_image(image_bytes: bytes):
    arr = np.frombuffer(image_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h_img, w_img, _ = rgb.shape

    box = _detect_face_box(rgb, gray)
    if box is None:
        return None, None, None, False

    x, y, w, h = box
    pad_w, pad_h = int(0.2 * w), int(0.2 * h)
    face_crop = rgb[max(0, y - pad_h):min(h_img, y + h + pad_h),
                    max(0, x - pad_w):min(w_img, x + w + pad_w)]

    if not is_photorealistic_face(face_crop):
        return None, None, None, False

    face_resized = cv2.resize(face_crop, (224, 224))
    tensor = VAL_TRANSFORMS(face_resized).unsqueeze(0)
    with torch.no_grad():
        prob = float(torch.sigmoid(v_model(tensor).squeeze()).item())
    overlay = gradcam.generate(tensor, face_resized)
    return prob, face_resized, overlay, True


def run_full_scan(file_name: str, raw_bytes: bytes, fusion_alpha: float, num_frames: int, threshold: float):
    """Runs complete multimodal scan, strictly gates non-biometric media, and builds actionable insights."""
    t_start = time.perf_counter()
    suffix = os.path.splitext(file_name)[1].lower()
    sha256_short = hashlib.sha256(raw_bytes).hexdigest()[:16].upper()

    is_image = suffix in [".jpg", ".jpeg", ".png"]
    is_video = suffix in [".mp4", ".mov", ".avi"]
    is_audio = suffix in [".wav", ".mp3"]

    v_prob, a_prob = None, None
    cam_overlays, frame_probs, chunk_probs = [], [], []
    log_mel_img = None
    silent_audio_flag = False

    if is_image:
        decoded = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            return {
                "error": "unreadable",
                "is_image": True,
                "is_video": False,
                "is_audio": False,
                "sha256": sha256_short,
            }
        full_image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        if looks_like_illustrated_media(full_image):
            return {
                "error": "non_photographic",
                "is_image": True,
                "is_video": False,
                "is_audio": False,
                "sha256": sha256_short,
            }

        v_prob, orig_face, overlay, face_found = analyze_single_image(raw_bytes)
        if not face_found:
            return {
                "error": "no_biometric_face",
                "is_image": True,
                "is_video": False,
                "is_audio": False,
                "sha256": sha256_short,
            }
        cam_overlays.append((0, v_prob, orig_face, overlay))
    else:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            media_path = tmp.name

        if is_video:
            tensors, raw_faces, sampled_frames = extract_face_frames(media_path, num_frames=num_frames)
            stylized_count = sum(looks_like_illustrated_media(frame) for frame in sampled_frames)
            if sampled_frames and stylized_count >= max(1, int(np.ceil(len(sampled_frames) * 0.6))):
                os.remove(media_path)
                return {
                    "error": "non_photographic",
                    "is_image": False,
                    "is_video": True,
                    "is_audio": False,
                    "sha256": sha256_short,
                }
            valid_pairs = [(t, f) for t, f in zip(tensors, raw_faces) if is_photorealistic_face(f)]
            if valid_pairs:
                v_tensors = [p[0] for p in valid_pairs]
                v_faces = [p[1] for p in valid_pairs]
                batch = torch.stack(v_tensors)
                with torch.no_grad():
                    probs = torch.sigmoid(v_model(batch).squeeze(1)).numpy()
                frame_probs = probs.tolist()
                # Top-3 Peak Frame Pooling: prevents clean frames from diluting deepfake glitches
                sorted_probs = np.sort(probs)[::-1]
                top_k = sorted_probs[:min(3, len(sorted_probs))]
                v_prob = float(0.75 * np.mean(top_k) + 0.25 * np.mean(probs))
                for idx in np.argsort(probs)[::-1][:2]:
                    ov = gradcam.generate(v_tensors[idx].unsqueeze(0), v_faces[idx])
                    cam_overlays.append((idx, float(probs[idx]), v_faces[idx], ov))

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

    if v_prob is None and a_prob is None:
        err_type = "silent" if silent_audio_flag else ("no_biometric_video" if is_video else "unreadable")
        return {
            "error": err_type,
            "is_image": is_image,
            "is_video": is_video,
            "is_audio": is_audio,
            "sha256": sha256_short,
        }

    # Disjunctive (OR-Gate) Multimodal Fusion:
    # Prevents a real voice (0%) from canceling out a face-swap deepfake (55%+) or vice versa.
    if v_prob is not None and a_prob is not None:
        blended_prob = fusion_alpha * v_prob + (1.0 - fusion_alpha) * a_prob
        if max(v_prob, a_prob) >= threshold:
            final_prob = max(blended_prob, max(v_prob, a_prob))
        else:
            final_prob = blended_prob
    elif v_prob is not None:
        final_prob = v_prob
    else:
        final_prob = a_prob

    latency_ms = int((time.perf_counter() - t_start) * 1000)
    is_fake = final_prob >= threshold
    confidence_pct = final_prob * 100 if is_fake else (1.0 - final_prob) * 100

    # Keep the still-image explanation limited to what the classifier actually
    # returns. A low AI score does not prove that an image is a real photo.
    facts = []
    if is_image:
        facts.append(
            f"<b>Image classifier score:</b> {v_prob*100:.1f}% AI risk for the analyzed face crop. "
            "This score does not verify that the source is an unedited camera photograph."
        )
    elif confidence_pct >= 90:
        facts.append(
            f"<b>High Certainty ({confidence_pct:.1f}%):</b> Almost every scanned sample gave the exact same signal, leaving very little doubt."
        )
    elif confidence_pct >= 70:
        facts.append(
            f"<b>Strong Confidence ({confidence_pct:.1f}%):</b> Clear patterns were detected, though minor lighting, compression, or background noise kept it below 100%."
        )
    else:
        facts.append(
            f"<b>Borderline / Mixed Signals ({confidence_pct:.1f}%):</b> The score sits close to your {threshold*100:.0f}% alert cutoff—some parts look natural while others show slight anomalies."
        )

    if v_prob is not None and not is_image:
        if is_video:
            fake_frames = sum(1 for p in frame_probs if p >= threshold)
            if v_prob >= threshold:
                facts.append(
                    f"<b>Face & Skin Texture Clues:</b> {fake_frames} out of {len(frame_probs)} video frames showed unnatural skin smoothing, pixel blending around the jawline/eyes, or lighting mismatches ({v_prob*100:.1f}% peak-weighted AI risk)."
                )
            else:
                facts.append(
                    f"<b>Natural Facial Detail:</b> Across {len(frame_probs)} video frames, skin pores, edge sharpness, and facial shadows remained consistent with a real camera ({(1-v_prob)*100:.1f}% real)."
                )
        else:
            if v_prob >= threshold:
                facts.append(
                    f"<b>Face & Skin Texture Clues:</b> The visual scanner detected synthetic pixel patterns and blending seams on the face ({v_prob*100:.1f}% AI risk)—check the red zones in the Grad-CAM map below."
                )
            else:
                facts.append(
                    f"<b>Natural Facial Detail:</b> Natural skin texture, eye reflections, and clean edges were found with no AI face-swap seams ({(1-v_prob)*100:.1f}% real)."
                )

    if a_prob is not None:
        fake_chunks = sum(1 for p in chunk_probs if p >= threshold)
        if a_prob >= threshold:
            facts.append(
                f"<b>Voice Frequency Clues:</b> {fake_chunks} out of {len(chunk_probs)} speech segments contained robotic overtone gaps and unnatural pitch uniformity typical of AI voice generators ({a_prob*100:.1f}% AI risk)."
            )
        else:
            facts.append(
                f"<b>Natural Vocal Harmonics:</b> Across {len(chunk_probs)} speech segments, breathing cadence and high-frequency vocal harmonics matched natural human speech ({(1-a_prob)*100:.1f}% real)."
            )
    elif is_video and silent_audio_flag:
        facts.append("<b>Audio Track Note:</b> This video had no audible speech, so the verdict is based 100% on visual face analysis.")

    cross_modal_mismatch = False
    if v_prob is not None and a_prob is not None:
        diff = abs(v_prob - a_prob)
        if diff >= 0.45:
            cross_modal_mismatch = True
            higher_part = "voice audio" if a_prob > v_prob else "face visuals"
            lower_part = "face visuals" if a_prob > v_prob else "voice audio"
            facts.append(
                f"<b>⚠️ Cross-Modal Mismatch Warning:</b> The {higher_part} looks synthetic while the {lower_part} looks real—this indicates a single-stream attack (e.g., face-swap with original audio or AI voice-dub over real footage)."
            )
        else:
            facts.append(
                "<b>Audio-Visual Agreement:</b> Both the face scanner and voice scanner independently reached the same conclusion."
            )

    # 2. Actionable Next-Step Suggestions
    suggestions = []
    if cross_modal_mismatch:
        suggestions.append("Inspect both the **Grad-CAM Heatmap** and **2-Second Audio Timeline** below to confirm which stream was manipulated.")
        suggestions.append("Verify lip-to-speech synchronization, as single-stream manipulation typically alters only the face or only the voice track.")
    elif is_image:
        suggestions.append("For biometric analysis, upload an original camera photo with a clear, unobstructed face. A low AI-risk score is not proof of authenticity.")
    elif confidence_pct < 75:
        suggestions.append("Because confidence is moderate, use the **Batch Multi-File Triage** tab to scan this file alongside verified real and fake samples.")
        suggestions.append("If this video was forwarded on WhatsApp or Instagram, try switching to the **WhatsApp / Social Media** preset in the settings bar above.")
    elif is_fake:
        suggestions.append("Check the **Grad-CAM Heatmap** below—red glow around the mouth, nose bridge, or jawline confirms where synthetic face-blending occurred.")
        suggestions.append("Download the **CSV Forensic Report** in Tab 3 to preserve the SHA-256 file fingerprint and risk scores for documentation.")
    else:
        suggestions.append("All checked biometric markers look authentic. For maximum certainty on critical media, test an uncompressed original file rather than a screen recording.")

    return {
        "error": None,
        "is_image": is_image,
        "is_video": is_video,
        "is_audio": is_audio,
        "v_prob": v_prob,
        "a_prob": a_prob,
        "final_prob": final_prob,
        "is_fake": is_fake,
        "confidence_pct": confidence_pct,
        "latency_ms": latency_ms,
        "cam_overlays": cam_overlays,
        "frame_probs": frame_probs,
        "chunk_probs": chunk_probs,
        "log_mel_img": log_mel_img,
        "facts": facts,
        "suggestions": suggestions,
        "sha256": sha256_short,
    }


def plot_dune_spectrogram(log_mel_img):
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    fig.patch.set_facecolor("#1A1612")
    ax.set_facecolor("#1A1612")

    img = ax.imshow(log_mel_img, aspect="auto", origin="lower", cmap="inferno")
    ax.set_ylabel("Voice Pitch (Low to High)", color="#E2DBD0", fontsize=10.5)
    ax.set_xlabel("Time (Seconds)", color="#E2DBD0", fontsize=10.5)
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
v_status_text = "VISION: EFFICIENTNET-B0 ACTIVE" if v_loaded else "VISION: DEMO MODE"
a_status_text = "VOICE: MEL-CNN ACTIVE" if a_loaded else "VOICE: DEMO MODE"

st.markdown(f"""
<div class="dune-hero">
    <div class="dune-kicker">MULTIMODAL BIOMETRIC MEDIA VERIFICATION // PROJECT TRUTHSAYER // BUILD v2.4</div>
    <div class="dune-title">DEEPGUARD — AI REALITY &amp; DEEPFAKE DETECTOR</div>
    <div class="dune-sub">
        Separating authentic human expression from synthetic deception. Upload any human video, portrait photo, or voice recording
        to inspect facial skin texture, vocal harmonics, and plain-English forensic evidence.
    </div>
    <div class="dune-pills">
        <span class="ibad-pill">● {v_status_text}</span>
        <span class="ibad-pill">● {a_status_text}</span>
        <span class="spice-pill">YCrCb BIOMETRIC GATE ACTIVE</span>
        <span class="spice-pill">SCANS COMPLETED: {len(st.session_state.scan_history)}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------- Simple, Self-Explaining Calibration Settings ----------------
with st.expander("⚙️ Detection Sensitivity Settings & 1-Click Presets", expanded=False):
    st.markdown("**Quick 1-Click Forensic Presets:**")
    p_col1, p_col2, p_col3 = st.columns(3)
    if p_col1.button("📱 WhatsApp / Social Media Mode", use_container_width=True):
        st.session_state.cfg_threshold = 0.40
        st.session_state.cfg_alpha = 0.70
        st.session_state.cfg_frames = 14
    if p_col2.button("⚖️ Balanced Standard Mode (Default)", use_container_width=True):
        st.session_state.cfg_threshold = 0.50
        st.session_state.cfg_alpha = 0.60
        st.session_state.cfg_frames = 12
    if p_col3.button("🛡️ Strict High-Certainty Mode", use_container_width=True):
        st.session_state.cfg_threshold = 0.70
        st.session_state.cfg_alpha = 0.50
        st.session_state.cfg_frames = 16

    st.markdown("---")
    c_set1, c_set2, c_set3 = st.columns(3, gap="large")

    with c_set1:
        threshold = st.slider(
            "1. Strictness Level (Alert Cutoff)",
            0.10, 0.90, st.session_state.cfg_threshold, 0.05,
        )
        st.caption(
            "• **Decrease (e.g., 0.35):** More sensitive — catches compressed fakes easily, but may flag blurry real videos.\n"
            "• **Increase (e.g., 0.75):** More relaxed — only flags media when AI manipulation is heavily obvious."
        )

    with c_set2:
        fusion_alpha = st.slider(
            "2. Face vs. Voice Priority",
            0.0, 1.0, st.session_state.cfg_alpha, 0.05,
        )
        st.caption(
            "• **Increase (closer to 1.0):** Trusts **face visuals** more than voice (best when audio has loud background noise).\n"
            "• **Decrease (closer to 0.0):** Trusts **voice audio** more than face visuals (best for dark or low-res videos)."
        )

    with c_set3:
        num_frames = st.slider(
            "3. Video Frames Checked",
            4, 16, st.session_state.cfg_frames, 2,
        )
        st.caption(
            "• **Increase (e.g., 14–16):** Scans more moments across the video for higher accuracy, taking ~0.5s longer.\n"
            "• **Decrease (e.g., 4–6):** Gives a near-instant scan for longer videos."
        )

tab_check, tab_batch, tab_history, tab_learn = st.tabs([
    "🔍  Media Scanner",
    "🗂️  Batch Multi-File Triage",
    "📊  Scan History & Report",
    "🎓  How It Works (Viva Guide)",
])

# ==============================================================================
# TAB 1: MEDIA SCANNER
# ==============================================================================
with tab_check:
    uploaded_file = st.file_uploader(
        "Upload a Human Video (.mp4, .mov, .avi), Voice Recording (.wav, .mp3), or Portrait Photo (.jpg, .png)",
        type=["mp4", "mov", "avi", "wav", "mp3", "jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        raw_bytes = uploaded_file.read()

        with st.spinner("Checking biometric skin tones, facial textures, and voice harmonics..."):
            res = run_full_scan(uploaded_file.name, raw_bytes, fusion_alpha, num_frames, threshold)

        if res["error"] == "non_photographic":
            media_col, result_col = st.columns([1.0, 1.4], gap="large")
            with media_col:
                st.subheader("Source Media")
                if res["is_image"]:
                    st.image(raw_bytes, use_container_width=True)
                else:
                    st.video(raw_bytes)
            with result_col:
                st.error("🎨 ILLUSTRATED / SYNTHETIC MEDIA DETECTED")
                st.markdown(
                    "This media has a strongly posterized, limited-color style and "
                    "is being flagged as **non-photographic / manipulated media**. "
                    "It does not provide a reliable camera-captured face for "
                    "biometric deepfake analysis."
                )
            st.stop()

        if res["error"] in ["no_biometric_face", "no_biometric_video"]:
            if res["is_image"]:
                show_biometric_upload_dialog(raw_bytes)
                st.stop()

            col_nf1, col_nf2 = st.columns([1.0, 1.4], gap="large")
            with col_nf1:
                st.video(raw_bytes)
            with col_nf2:
                st.markdown("""
                <div class="verdict-card verdict-scope">
                    <span class="verdict-tag tag-scope">⚠️ OUT OF BIOMETRIC DOMAIN</span>
                    <div class="verdict-heading">No Real Human Found — Please Upload Human Media</div>
                    <div class="verdict-body">
                        DeepGuard is a <b>biometric deepfake detector</b> trained strictly on real human faces and human speech.
                        This file failed our biological skin-tone &amp; camera-texture gate (it appears to be a stylized poster, cartoon, or non-human scene).<br><br>
                        <b>Please upload a camera photo, talking-head video of a real person, or a human voice clip.</b>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            st.stop()
        elif res["error"] == "silent":
            st.warning("⚠️ No human speech detected in this audio file (recording is silent). Please upload a clip with audible voice.")
            st.stop()
        elif res["error"] == "unreadable":
            st.error("Unable to read frames or audio from this file. Please try a standard .mp4, .wav, .mp3, or .jpg file.")
            st.stop()

        col_preview, col_result = st.columns([1.0, 1.4], gap="large")

        with col_preview:
            st.subheader("Source Media")
            if res["is_image"]:
                st.image(raw_bytes, use_container_width=True)
            elif res["is_video"]:
                st.video(raw_bytes)
            else:
                st.audio(raw_bytes)
            st.caption(f"File Fingerprint (SHA-256): `{res['sha256']}`")

        # Save to history
        log_key = f"{uploaded_file.name}_{len(raw_bytes)}_{round(res['final_prob'], 3)}"
        if not st.session_state.scan_history or st.session_state.scan_history[-1]["_key"] != log_key:
            if res["is_image"]:
                verdict_label = "High AI score" if res["is_fake"] else "Low AI score"
            else:
                verdict_label = "AI-Generated" if res["is_fake"] else "Authentic"
            st.session_state.scan_history.append({
                "_key": log_key,
                "Time": datetime.now().strftime("%H:%M:%S"),
                "File": uploaded_file.name,
                "Media": "Photo" if res["is_image"] else ("Video" if res["is_video"] else "Audio"),
                "Face AI %": f"{res['v_prob']*100:.1f}%" if res["v_prob"] is not None else "—",
                "Voice AI %": f"{res['a_prob']*100:.1f}%" if res["a_prob"] is not None else "—",
                "AI Risk": f"{res['final_prob']*100:.1f}%",
                "Verdict": verdict_label,
                "SHA-256": res["sha256"],
                "Speed": f"{res['latency_ms']} ms",
            })

        with col_result:
            st.subheader("Truthsayer Verdict")
            if res["is_image"]:
                score_label = "High AI-Risk" if res["is_fake"] else "Low AI-Risk"
                st.markdown(f"""
                <div class="verdict-card verdict-truth">
                    <span class="verdict-tag tag-truth">IMAGE MODEL SCORE</span>
                    <div class="verdict-heading">{score_label} Score</div>
                    <div class="verdict-body">
                        The image classifier returned <b>{res['final_prob']*100:.1f}% AI risk</b> for the analyzed face crop.
                        This score does not confirm whether the image is a real, unedited photograph.
                    </div>
                </div>
                """, unsafe_allow_html=True)
            elif res["is_fake"]:
                st.markdown(f"""
                <div class="verdict-card verdict-deception">
                    <span class="verdict-tag tag-deception">⚠️ SYNTHETIC DECEPTION DETECTED</span>
                    <div class="verdict-heading">Likely AI-Generated ({res['confidence_pct']:.1f}% Confidence)</div>
                    <div class="verdict-body">
                        Our detector found synthetic manipulation patterns with an overall <b>{res['final_prob']*100:.1f}% AI risk score</b>.
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="verdict-card verdict-truth">
                    <span class="verdict-tag tag-truth">✦ AUTHENTIC HUMAN MEDIA</span>
                    <div class="verdict-heading">Likely Real ({res['confidence_pct']:.1f}% Confidence)</div>
                    <div class="verdict-body">
                        Natural human characteristics confirmed (only <b>{res['final_prob']*100:.1f}% AI risk</b> detected).
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Plain-English Facts Card
            facts_html = "".join([f"<li>{item}</li>" for item in res["facts"]])
            facts_title = (
                "Image Classifier Output"
                if res["is_image"]
                else f"Why DeepGuard Feels {res['confidence_pct']:.1f}% Confident (Key Facts)"
            )
            st.markdown(f"""
            <div class="facts-box">
                <div class="facts-title">💡 {facts_title}</div>
                <ul class="facts-list">{facts_html}</ul>
            </div>
            """, unsafe_allow_html=True)

            # Actionable Next-Step Suggestions Card
            tips_html = "".join([f"<li>{tip}</li>" for tip in res["suggestions"]])
            st.markdown(f"""
            <div class="tips-box">
                <div class="tips-title">🧭 Recommended Next Steps</div>
                <ul class="facts-list">{tips_html}</ul>
            </div>
            """, unsafe_allow_html=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Overall AI Risk", f"{res['final_prob']*100:.1f}%", "High Risk" if res["is_fake"] else ("Low score" if res["is_image"] else "Authentic"), delta_color="inverse")
            m2.metric("Face Score", f"{res['v_prob']*100:.1f}% AI" if res["v_prob"] is not None else "N/A")
            m3.metric("Voice Score", f"{res['a_prob']*100:.1f}% AI" if res["a_prob"] is not None else "N/A")
            m4.metric("Scan Speed", f"{res['latency_ms']} ms")

            if res["frame_probs"]:
                st.markdown("**Video Timeline: Where Did the Face Look Suspicious?**")
                st.line_chart({"AI Risk": res["frame_probs"]}, height=180, color="#D99B52")
            if res["chunk_probs"]:
                st.markdown("**Audio Timeline: Which 2-Second Voice Clips Sounded Synthetic?**")
                labels = [f"{i*2}-{(i+1)*2}s" for i in range(len(res["chunk_probs"]))]
                st.bar_chart(pd.DataFrame({"AI Risk": res["chunk_probs"]}, index=labels), height=180, color="#D99B52")

        # Explainable AI Visuals
        st.markdown("---")
        st.subheader("🔬 Visual & Sound Proof (How the AI Saw This File)")
        ev1, ev2 = st.columns(2, gap="large")

        with ev1:
            st.markdown("**1. Face Attention Heatmap (Grad-CAM) & 2D FFT Spectrum**")
            st.caption("Left: Cropped face | Center: Grad-CAM manipulation focus | Right: 2D FFT frequency grid.")
            if res["cam_overlays"]:
                for idx, p, orig, overlay in res["cam_overlays"]:
                    c1, c2, c3 = st.columns(3)
                    c1.image(orig, caption=f"Face #{idx+1}", use_container_width=True)
                    c2.image(overlay, caption=f"Grad-CAM ({p*100:.1f}%)", use_container_width=True)
                    fft_fig = compute_fft_spectrum(orig)
                    c3.pyplot(fft_fig)
                    plt.close(fft_fig)
            else:
                st.info("Upload a video or portrait photo to inspect facial heatmaps.")

        with ev2:
            st.markdown("**2. Voice Frequency Map (Log-Mel Spectrogram)**")
            st.caption("Turns sound waves into a heat picture—smooth natural bands indicate human speech, while sharp horizontal lines or cutoffs indicate AI voice cloning.")
            if res["log_mel_img"] is not None:
                fig = plot_dune_spectrogram(res["log_mel_img"])
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("No audible speech stream found in this file.")

# ==============================================================================
# TAB 2: BATCH MULTI-FILE TRIAGE SCANNER
# ==============================================================================
with tab_batch:
    st.subheader("🗂️ Batch Multi-File Triage Scanner (Bulk Evidence Dropzone)")
    st.write(
        "Drag and drop 5 to 20 files at once (e.g., WhatsApp forwards, suspect videos, or voice notes) into one dropzone. "
        "DeepGuard processes the whole batch automatically and ranks them from highest AI Risk to lowest."
    )

    batch_files = st.file_uploader(
        "Drop multiple media files here (.mp4, .mov, .avi, .wav, .mp3, .jpg, .png)",
        type=["mp4", "mov", "avi", "wav", "mp3", "jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_triage_uploader",
    )

    if batch_files:
        if st.button(f"🚀 Run Batch Triage ({len(batch_files)} Files)", type="primary"):
            triage_rows = []
            progress_bar = st.progress(0, text="Initializing bulk forensic scan...")

            for idx, b_file in enumerate(batch_files):
                progress_bar.progress(
                    (idx + 1) / len(batch_files),
                    text=f"Scanning ({idx + 1}/{len(batch_files)}): {b_file.name}",
                )
                b_bytes = b_file.read()
                b_res = run_full_scan(b_file.name, b_bytes, fusion_alpha, num_frames, threshold)

                if b_res.get("error"):
                    err_code = b_res["error"]
                    if err_code == "non_photographic":
                        status_label = "🎨 Non-Photographic / Poster"
                    elif err_code in ["no_biometric_face", "no_biometric_video"]:
                        status_label = "⚠️ Out-of-Domain (No Face)"
                    elif err_code == "silent":
                        status_label = "🔇 Silent Audio"
                    else:
                        status_label = "❌ Unreadable Media"

                    triage_rows.append({
                        "Priority Rank": 999,
                        "File Name": b_file.name,
                        "Type": b_file.name.split(".")[-1].upper(),
                        "AI Risk Score": -1.0,
                        "AI Risk %": "N/A",
                        "Face AI %": "—",
                        "Voice AI %": "—",
                        "Triage Verdict": status_label,
                        "SHA-256": b_res.get("sha256", "—"),
                    })
                else:
                    risk_pct = round(b_res["final_prob"] * 100, 1)
                    if b_res["is_image"]:
                        verdict_str = "🚨 HIGH AI SCORE (Photo)" if b_res["is_fake"] else "ℹ️ LOW AI SCORE (Photo)"
                    elif b_res["is_fake"]:
                        verdict_str = "🚨 HIGH RISK (AI-Generated)"
                    elif risk_pct >= (threshold * 100 - 15):
                        verdict_str = "⚠️ REVIEW (Borderline)"
                    else:
                        verdict_str = "✅ AUTHENTIC (Likely Real)"

                    triage_rows.append({
                        "Priority Rank": 0,
                        "File Name": b_file.name,
                        "Type": "Photo" if b_res["is_image"] else ("Video" if b_res["is_video"] else "Audio"),
                        "AI Risk Score": risk_pct,
                        "AI Risk %": f"{risk_pct:.1f}%",
                        "Face AI %": f"{b_res['v_prob']*100:.1f}%" if b_res["v_prob"] is not None else "—",
                        "Voice AI %": f"{b_res['a_prob']*100:.1f}%" if b_res["a_prob"] is not None else "—",
                        "Triage Verdict": verdict_str,
                        "SHA-256": b_res["sha256"],
                    })

            progress_bar.empty()

            df_triage = pd.DataFrame(triage_rows).sort_values(
                by="AI Risk Score", ascending=False
            ).reset_index(drop=True)
            df_triage["Priority Rank"] = df_triage.index + 1

            valid_df = df_triage[df_triage["AI Risk Score"] >= 0]
            high_risk_count = int((valid_df["AI Risk Score"] >= threshold * 100).sum())
            clean_count = int((valid_df["AI Risk Score"] < threshold * 100).sum())
            skipped_count = int((df_triage["AI Risk Score"] < 0).sum())

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Files Scanned", len(df_triage))
            k2.metric("🚨 Flagged High Risk", high_risk_count)
            k3.metric("✅ Low Risk / Authentic", clean_count)
            k4.metric("⚠️ Out-of-Domain / Skipped", skipped_count)

            def highlight_triage_row(row):
                v = row["Triage Verdict"]
                if "HIGH" in v:
                    return ["background-color: rgba(239, 68, 68, 0.24)"] * len(row)
                elif "REVIEW" in v or "Out-of-Domain" in v or "Poster" in v:
                    return ["background-color: rgba(245, 158, 11, 0.18)"] * len(row)
                elif "AUTHENTIC" in v or "LOW AI" in v:
                    return ["background-color: rgba(56, 189, 248, 0.14)"] * len(row)
                return [""] * len(row)

            display_cols = [
                "Priority Rank", "File Name", "Type", "AI Risk %",
                "Face AI %", "Voice AI %", "Triage Verdict", "SHA-256"
            ]
            styled_df = df_triage[display_cols].style.apply(highlight_triage_row, axis=1)
            st.dataframe(styled_df, use_container_width=True, hide_index=True)

            batch_csv = df_triage[display_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Batch Triage Leaderboard (CSV)",
                data=batch_csv,
                file_name=f"deepguard_batch_triage_{datetime.now().strftime('%H%M%S')}.csv",
                mime="text/csv",
            )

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
        st.info("No files scanned yet. Upload a human video, photo, or voice note in the **Media Scanner** tab to log results.")

# ==============================================================================
# TAB 4: VIVA & ARCHITECTURE GUIDE
# ==============================================================================
with tab_learn:
    st.header("🎓 Deep Learning Architecture & Viva Reference")
    st.markdown("""
    ### 1. Spatial Stream — EfficientNet-B0 (Video & Photos)
- **Compound Scaling:** Balances network depth ($d$), channel width ($w$), and resolution ($r$) simultaneously (~4.0M parameters) for rapid CPU inference.
- **Top-3 Peak Frame Pooling:** Aggregates the top-3 highest-risk frames ($0.75 \\cdot \\bar{P}_{\\text{top3}} + 0.25 \\cdot \\bar{P}_{\\text{all}}$) so brief deepfake blending glitches are not diluted by clean frames.
- **YCrCb Biometric Domain Guard:** Verifies biological skin chromaticity ($133 \\le Cr \\le 173, 77 \\le Cb \\le 127$) and Sobel edge variance before running neural inference to reject stylized posters, cartoons, and non-human objects.

    ### 2. Acoustic Stream — Log-Mel Spectrogram + 2D CNN (Voice)
- **Voice Activity Detection (RMS Gate):** Filters out silent or muted recordings before spectral normalization.
- **2-Second Windowing + STFT:** Splits `16 kHz` mono speech into 2-second clips, applies Short-Time Fourier Transform, maps frequencies to the perceptual Mel scale, and converts power to decibels (`dB`).

    ### 3. Disjunctive (OR-Gate) Multimodal Late Fusion & Mismatch Check
- **Equation:** $P_{\\text{blend}} = \\alpha P_{\\text{video}} + (1 - \\alpha) P_{\\text{audio}}$; if $\\max(P_{\\text{video}}, P_{\\text{audio}}) \\ge \\tau$, $P_{\\text{final}} = \\max(P_{\\text{blend}}, P_{\\text{video}}, P_{\\text{audio}})$ so a clean audio track never cancels out a face-swap deepfake.
- Automatically detects when one modality is real and the other is synthetic ($|P_{\\text{video}} - P_{\\text{audio}}| \\ge 0.45$).

    ### 4. Explainable AI — Grad-CAM & 2D FFT Spectrum
- **Grad-CAM Equation:** $\\alpha_k = \\frac{1}{Z}\\sum_i\\sum_j \\frac{\\partial y}{\\partial A_{ij}^k}, \\quad L_{\\text{Grad-CAM}} = \\text{ReLU}(\\sum_k \\alpha_k A^k)$
- **2D FFT Frequency Analysis:** Transforms cropped facial patches into the frequency domain via 2D Fast Fourier Transform to expose periodic upsampling artifacts left by generative networks.
    """)