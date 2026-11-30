import cv2
import numpy as np
import torch
from torchvision import transforms

# Safely load Haar Cascade if supported by this OpenCV build
FACE_CASCADE = None
if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    clf = cv2.CascadeClassifier(cascade_path)
    if not clf.empty():
        FACE_CASCADE = clf

# Standard ImageNet normalization expected by EfficientNet-B0
VAL_TRANSFORMS = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _detect_face_box(rgb: np.ndarray, gray: np.ndarray):
    """
    Detects the primary face bounding box (x, y, w, h).
    Uses Haar Cascade when available, otherwise falls back to YCrCb skin-chroma
    contour localization so it works across all OpenCV 4.x/5.x wheels.
    """
    if FACE_CASCADE is not None:
        faces = FACE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        if len(faces) > 0:
            return max(faces, key=lambda b: b[2] * b[3])

    # Fallback: YCrCb skin-tone segmentation (standard in computer vision)
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    mask = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 2500:
            return cv2.boundingRect(largest)

    return None


def extract_face_frames(video_path: str, num_frames: int = 8):
    """
    Uniformly samples `num_frames` from a video, crops the primary face with a 20%
    margin (to preserve jawline/hairline blending artifacts), and returns normalized tensors.
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return [], [], []

    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    tensors = []
    raw_faces = []
    sampled_frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        sampled_frames.append(cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h_img, w_img, _ = rgb.shape

        box = _detect_face_box(rgb, gray)

        if box is not None:
            x, y, w, h = box
            # Add 20% padding around the face to capture boundary blending seams
            pad_w, pad_h = int(0.2 * w), int(0.2 * h)
            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(w_img, x + w + pad_w)
            y2 = min(h_img, y + h + pad_h)
            face_crop = rgb[y1:y2, x1:x2]
        else:
            # Center-crop fallback
            side = min(h_img, w_img)
            y1 = (h_img - side) // 2
            x1 = (w_img - side) // 2
            face_crop = rgb[y1:y1 + side, x1:x1 + side]

        face_resized = cv2.resize(face_crop, (224, 224))
        raw_faces.append(face_resized)
        tensors.append(VAL_TRANSFORMS(face_resized))

    cap.release()
    return tensors, raw_faces, sampled_frames
