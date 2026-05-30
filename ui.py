from typing import Dict, Optional
import cv2
import numpy as np
from PIL import Image, ImageSequence


def draw_debug_overlay(frame: np.ndarray, data: Dict) -> None:
    """
    Compact Modern UI
    """

    # =====================================================
    # PANEL MINI KIRI ATAS
    # =====================================================
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (10, 10),
        (250, 120),
        (25, 25, 25),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.5,
        frame,
        0.5,
        0,
        frame
    )

    # =====================================================
    # JUDUL
    # =====================================================
    cv2.putText(
        frame,
        "KICAU MANIA",
        (20, 35),
        cv2.FONT_HERSHEY_DUPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    # =====================================================
    # STATUS
    # =====================================================
    state = data.get("state", "UNKNOWN")

    colors = {
        "IDLE": (120, 120, 120),
        "MOUTH_COVERED": (0, 255, 255),
        "WAVING": (255, 150, 0),
        "DANCE_DETECTED": (0, 255, 0),
        "COOLDOWN": (0, 0, 255),
    }

    state_color = colors.get(
        state,
        (255, 255, 255)
    )

    cv2.circle(
        frame,
        (25, 60),
        6,
        state_color,
        -1
    )

    cv2.putText(
        frame,
        f"{state}",
        (40, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    # =====================================================
    # MOUTH
    # =====================================================
    if data.get("mouth_center"):

        mx, my = data["mouth_center"]

        cv2.circle(
            frame,
            (int(mx), int(my)),
            7,
            (0, 255, 255),
            -1
        )

    # =====================================================
    # HANDS
    # =====================================================
    hands = [
        ("left_hand", (0, 255, 0)),
        ("right_hand", (255, 0, 255))
    ]

    for hand_key, color in hands:

        hand = data.get(hand_key)

        if not hand:
            continue

        for x, y in hand["landmarks"]:

            cv2.circle(
                frame,
                (int(x), int(y)),
                2,
                color,
                -1
            )

        wx, wy = hand["wrist"]

        cv2.circle(
            frame,
            (int(wx), int(wy)),
            8,
            color,
            2
        )

    # =====================================================
    # TRAJECTORY
    # =====================================================
    trajectory = data.get(
        "trajectory",
        []
    )

    for i in range(
        1,
        len(trajectory)
    ):

        p0 = trajectory[i - 1]
        p1 = trajectory[i]

        cv2.line(
            frame,
            (int(p0[0]), int(p0[1])),
            (int(p1[0]), int(p1[1])),
            (255, 255, 0),
            2
        )

    # =====================================================
    # WAVE INFO
    # =====================================================
    wave = data.get("wave")

    if wave:

        cv2.putText(
            frame,
            f"Conf : {wave.confidence:.2f}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.putText(
            frame,
            f"Speed : {wave.avg_speed:.0f}",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )


# ==========================================================
# GIF PLAYER
# ==========================================================
class GifPlayer:

    def __init__(self, gif_path: str) -> None:

        self.gif_path = gif_path
        self.frames = []
        self.durations = []
        self.total_duration = 0.0

        self.playing = False
        self.start_time = 0.0
        self.loaded = False

        self._load()

    def _load(self) -> None:

        try:
            img = Image.open(
                self.gif_path
            )

        except FileNotFoundError:

            self.loaded = False
            return

        for frame in ImageSequence.Iterator(img):

            duration_ms = frame.info.get(
                "duration",
                100
            )

            frame_rgb = frame.convert(
                "RGB"
            )

            frame_np = np.array(
                frame_rgb
            )[:, :, ::-1]

            self.frames.append(
                frame_np
            )

            self.durations.append(
                duration_ms / 1000.0
            )

        self.total_duration = sum(
            self.durations
        )

        self.loaded = bool(
            self.frames
        )

    def start(
        self,
        now: float
    ) -> None:

        if not self.loaded:
            return

        self.playing = True
        self.start_time = now

    def stop(self) -> None:

        self.playing = False

    def get_frame(
        self,
        now: float
    ) -> Optional[np.ndarray]:

        if (
            not self.playing
            or not self.loaded
            or self.total_duration <= 0
        ):
            return None

        elapsed = (
            now - self.start_time
        ) % self.total_duration

        acc = 0.0

        for frame, duration in zip(
            self.frames,
            self.durations
        ):

            acc += duration

            if elapsed <= acc:
                return frame

        return self.frames[-1]


# ==========================================================
# GIF WINDOW
# ==========================================================
class GifWindow:

    def __init__(
        self,
        title: str = "Kicau Cat"
    ) -> None:

        self.title = title
        self.is_open = False

    def show(
        self,
        frame: np.ndarray
    ) -> None:

        if frame is None:
            return

        # ukuran GIF lebih kecil
        frame = cv2.resize(
            frame,
            (280, 280)
        )

        cv2.imshow(
            self.title,
            frame
        )

        self.is_open = True

    def hide(self) -> None:

        if self.is_open:

            cv2.destroyWindow(
                self.title
            )

            self.is_open = False