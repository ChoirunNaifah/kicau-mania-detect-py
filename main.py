import time
import cv2

from audio import AudioPlayer
from detector import DetectorConfig, KicauDetector
from ui import draw_debug_overlay, GifPlayer, GifWindow

# ==========================================================
# LOKASI FILE ASSET
# ==========================================================
ASSET_MUSIC_PATH = "assets/music.mp3"
ASSET_GIF_PATH = "assets/cat.gif"

# ==========================================================
# PENGATURAN APLIKASI
# ==========================================================

# True = kamera seperti selfie
# False = kamera normal
MIRROR_PREVIEW = False

# Waktu toleransi sebelum dance berhenti
DANCE_GRACE_S = 1


def main() -> None:
    """
    Fungsi utama program.
    """

    # ======================================================
    # KONFIGURASI DETEKTOR
    # ======================================================

    config = DetectorConfig(

        # Jarak maksimal tangan ke mulut
        mouth_distance_px=75.0,

        # Kecepatan minimal lambaian
        wave_speed_px_s=120.0,

        # Minimal perubahan arah
        wave_dir_changes=2,

        # Minimal perpindahan tangan
        wave_min_move_px=4.0,

        # Durasi analisis gerakan
        wave_window_s=1.0,

        # Dominasi gerakan horizontal
        wave_horizontal_ratio=1.2,

        # Lama tangan harus dekat mulut
        mouth_hold_s=0.25,

        # Lama waving harus stabil
        wave_hold_s=0.2,

        # Cooldown setelah trigger
        cooldown_s=2.0,
    )

    # ======================================================
    # MEMBUAT OBJECT
    # ======================================================

    detector = KicauDetector(config)

    audio = AudioPlayer(
        ASSET_MUSIC_PATH
    )

    gif = GifPlayer(
        ASSET_GIF_PATH
    )

    gif_window = GifWindow()

    # ======================================================
    # STATUS APLIKASI
    # ======================================================

    dance_live = False
    last_dance_active = 0.0

    # FPS Counter
    prev_time = time.time()

    # ======================================================
    # MEMBUKA WEBCAM
    # ======================================================

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Failed to open webcam.")
        return

    # ======================================================
    # MEMBUAT WINDOW
    # ======================================================

    cv2.namedWindow(
        "Kicau Mania Detector",
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
    "Kicau Mania Detector",
    800,
    500
)

    try:

        while True:

            # ==================================================
            # AMBIL FRAME DARI WEBCAM
            # ==================================================
            ok, frame = cap.read()

            if not ok:
                break

            # ==================================================
            # WAKTU SEKARANG
            # ==================================================
            now = time.time()

            # ==================================================
            # HITUNG FPS
            # ==================================================
            fps = 1 / max(
                now - prev_time,
                0.0001
            )

            prev_time = now

            # ==================================================
            # PROSES DETEKTOR AI
            # ==================================================
            data = detector.process(
                frame,
                now
            )

            # Tambahkan trajectory
            data["trajectory"] = (
                detector.motion.get_points()
            )

            # ==================================================
            # GAMBAR UI
            # ==================================================
            draw_debug_overlay(
                frame,
                data
            )

            # ==================================================
            # TAMPILKAN FPS
            # ==================================================
            cv2.putText(
                frame,
                f"FPS : {fps:.0f}",
                (frame.shape[1] - 140, 35),
                cv2.FONT_HERSHEY_DUPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # ==================================================
            # DETEKSI WAVE
            # ==================================================
            wave = data.get("wave")

            dance_active = (
                bool(data.get("left_near_mouth"))
                and bool(
                    wave and wave.is_waving
                )
            )

            # ==================================================
            # SIMPAN WAKTU GESTURE TERAKHIR
            # ==================================================
            if dance_active:
                last_dance_active = now

            # ==================================================
            # JIKA TRIGGER BERHASIL
            # ==================================================
            if data["triggered"]:

                dance_live = True

                audio.play_once()

            # ==================================================
            # JIKA DANCE BERHENTI
            # ==================================================
            if (
                dance_live
                and not dance_active
                and (
                    now
                    - last_dance_active
                ) > DANCE_GRACE_S
            ):

                dance_live = False

                audio.stop()

                gif.stop()

                gif_window.hide()

            # ==================================================
            # DANCE MODE AKTIF
            # ==================================================
            if dance_live:

                cv2.rectangle(
                    frame,
                    (0, 0),
                    (frame.shape[1], 60),
                    (40, 40, 40),
                    -1
                )

                cv2.putText(
                    frame,
                    "KICAU MODE ACTIVE",
                    (20, 40),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1,
                    (0, 255, 255),
                    2
                )

                if wave:

                    progress = int(
                        wave.confidence * 100
                    )

                    cv2.putText(
                        frame,
                        f"Gesture : {progress}%",
                        (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2
                    )

                if not gif.playing:
                    gif.start(now)

                cat_frame = gif.get_frame(now)

                if cat_frame is not None:
                    gif_window.show(
                        cat_frame
                    )

            else:

                gif.stop()

                gif_window.hide()

            # ==================================================
            # MIRROR CAMERA
            # ==================================================
            display = (
                cv2.flip(frame, 1)
                if MIRROR_PREVIEW
                else frame
            )

            # ==================================================
            # TAMPILKAN WINDOW
            # ==================================================
            cv2.imshow(
                "Kicau Mania Detector",
                display
            )

            # ==================================================
            # KONTROL KEYBOARD
            # ==================================================
            key = cv2.waitKey(1) & 0xFF

            # ESC atau Q
            if key in (
                27,
                ord("q")
            ):
                break

    finally:

        # ==================================================
        # BERSIHKAN RESOURCE
        # ==================================================
        cap.release()

        cv2.destroyAllWindows()

        gif_window.hide()

        detector.shutdown()

        audio.shutdown()


if __name__ == "__main__":
    main()