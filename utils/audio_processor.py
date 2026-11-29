import os
import subprocess
import tempfile
import cv2
import imageio_ffmpeg
import librosa
import numpy as np
import torch


def extract_audio_from_video(video_path: str) -> str | None:
    """Extracts mono 16kHz WAV audio from a video file using bundled FFmpeg."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    tmp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    out_wav = tmp_wav.name
    tmp_wav.close()

    cmd = [
        ffmpeg_exe, "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        out_wav,
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode == 0 and os.path.exists(out_wav) and os.path.getsize(out_wav) > 1000:
        return out_wav

    if os.path.exists(out_wav):
        os.remove(out_wav)
    return None


def audio_to_mel_chunks(audio_path: str, chunk_sec: float = 2.0, max_chunks: int = 5):
    """
    Splits audio into 2-second chunks (matching the exact training window of
    AudioSpectrogramCNN) and returns a batch tensor (N, 1, 128, 128) plus the
    full Log-Mel Spectrogram for visual display.
    """
    try:
        y, sr = librosa.load(audio_path, sr=16000, duration=chunk_sec * max_chunks)
    except Exception:
        return None, None

    if y is None or len(y) < 1600:
        return None, None

    # Full spectrogram for visual plotting
    full_mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, n_fft=2048, hop_length=512)
    full_log_mel = librosa.power_to_db(full_mel, ref=np.max)

    # Slice into 2.0s chunks matching training distribution
    chunk_samples = int(sr * chunk_sec)
    tensors = []

    for start in range(0, len(y), chunk_samples):
        segment = y[start:start + chunk_samples]
        if len(segment) < int(0.5 * sr):  # Skip tiny trailing fragments < 0.5s
            continue
        mel = librosa.feature.melspectrogram(y=segment, sr=sr, n_mels=128, n_fft=2048, hop_length=512)
        log_mel = librosa.power_to_db(mel, ref=np.max)
        norm = (log_mel - log_mel.min()) / (log_mel.max() - log_mel.min() + 1e-8)
        resized = cv2.resize(norm, (128, 128))
        tensors.append(torch.tensor(resized, dtype=torch.float32).unsqueeze(0))

    if not tensors:
        return None, full_log_mel

    batch_tensor = torch.stack(tensors)  # Shape: (N_chunks, 1, 128, 128)
    return batch_tensor, full_log_mel