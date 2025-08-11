import os
import time
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from fer import FER


def load_cascade(relative_path: str) -> cv2.CascadeClassifier:
    script_dir = os.path.dirname(__file__)
    cascade_path = os.path.join(script_dir, relative_path)
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        raise RuntimeError(f"Failed to load cascade: {cascade_path}")
    return cascade


def emotion_to_emoji(label: str) -> str:
    mapping = {
        "happy": "🙂",
        "angry": "😠",
        "sad": "😢",
        "surprise": "😮",
        "fear": "😨",
        "disgust": "🤢",
        "neutral": "😐",
    }
    return mapping.get(label, "😐")


class EmotionSmoother:
    def __init__(self, window_size: int = 5, min_confidence: float = 0.5) -> None:
        self.history: Dict[int, Deque[Tuple[str, float]]] = {}
        self.window_size = window_size
        self.min_confidence = min_confidence

    def update(self, face_id: int, label: Optional[str], conf: float) -> Tuple[str, float]:
        if face_id not in self.history:
            self.history[face_id] = deque(maxlen=self.window_size)

        if label is not None and conf >= self.min_confidence:
            self.history[face_id].append((label, conf))
        else:
            self.history[face_id].append(("neutral", 0.5))

        counts: Dict[str, List[float]] = {}
        for l, c in self.history[face_id]:
            counts.setdefault(l, []).append(c)
        best = max(counts.items(), key=lambda kv: (len(kv[1]), np.mean(kv[1])))
        return best[0], float(np.mean(best[1]))


def draw_confidence_bars(img: np.ndarray, items: List[Tuple[str, float]], origin: Tuple[int, int]) -> None:
    x, y = origin
    w, h, gap = 100, 10, 5
    for i, (label, score) in enumerate(items[:3]):
        y0 = y + i * (h + gap)
        cv2.rectangle(img, (x, y0), (x + w, y0 + h), (60, 60, 60), 1)
        cv2.rectangle(img, (x, y0), (x + int(w * max(0.0, min(1.0, score))), y0 + h), (0, 200, 0), -1)
        cv2.putText(img, f"{label}", (x + w + 6, y0 + h - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)


def main() -> None:
    # Haar for faces; FER for emotion classification
    face_cascade = load_cascade("haarcascade_frontalface_default.xml")
    fer = FER(mtcnn=False)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0)")

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    smoother = EmotionSmoother(window_size=5, min_confidence=0.5)
    next_face_id = 0
    last_boxes: List[Tuple[int, int, int, int]] = []

    def assign_ids(boxes: List[Tuple[int, int, int, int]]) -> Dict[int, Tuple[int, int, int, int]]:
        nonlocal last_boxes, next_face_id
        assigned: Dict[int, Tuple[int, int, int, int]] = {}
        # Simple sequential IDs each frame (kept simple for readability)
        for b in boxes:
            assigned[next_face_id] = b
            next_face_id += 1
        last_boxes = boxes
        return assigned

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = clahe.apply(gray)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=6, minSize=(60, 60))

        # If Haar misses faces, fallback to FER boxes
        if faces is None or len(faces) == 0:
            try:
                dets = fer.detect_emotions(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            except Exception:
                dets = []
            faces = [tuple(map(int, d.get("box", (0, 0, 0, 0)))) for d in dets if d.get("box")]

        id_to_box = assign_ids([(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces])

        for face_id, (x, y, w, h) in id_to_box.items():
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            roi = frame[y : y + h, x : x + w]

            label: Optional[str] = None
            conf: float = 0.0
            try:
                top = fer.top_emotion(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
            except Exception:
                top = None
            if top is not None:
                label, conf = str(top[0]).lower(), float(top[1])

            smooth_label, smooth_conf = smoother.update(face_id, label, conf)

            text = f"{smooth_label.capitalize()} {emotion_to_emoji(smooth_label)} {smooth_conf:.2f}"
            text_pos = (x, max(20, y - 8))
            cv2.putText(frame, text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

            # Simple bars for context
            bars = [
                (smooth_label, smooth_conf),
                ("neutral", 1.0 - smooth_conf * 0.6),
                ("angry" if smooth_label != "angry" else "sad", 0.35),
            ]
            draw_confidence_bars(frame, bars, (x, y + h + 14))

        cv2.imshow("Emotion Overlay (Haar + FER)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

