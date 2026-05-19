import cv2
import mediapipe as mp
import numpy as np
import time
import sqlite3
from datetime import datetime

# ─────────────────────────────────────────────
# DATABASE SETUP
# ─────────────────────────────────────────────

def init_db():
    """Inisialisasi database SQLite dan buat tabel jika belum ada."""
    conn = sqlite3.connect('strokecare_history.db')
    c    = conn.cursor()

    c.execute('''
        CREATE TABLE IF NOT EXISTS sesi_latihan (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            tanggal       TEXT NOT NULL,
            waktu         TEXT NOT NULL,
            jenis_latihan TEXT NOT NULL,
            repetisi      INTEGER NOT NULL,
            target_rep    INTEGER NOT NULL,
            tercapai      INTEGER NOT NULL,   -- 1=ya, 0=tidak
            durasi_detik  INTEGER NOT NULL
        )
    ''')
    conn.commit()
    conn.close()


def simpan_sesi(jenis_latihan, repetisi, target_rep, durasi_detik):
    """Simpan hasil satu set latihan ke database."""
    conn     = sqlite3.connect('strokecare_history.db')
    c        = conn.cursor()
    sekarang = datetime.now()
    tercapai = 1 if repetisi >= target_rep else 0

    c.execute('''
        INSERT INTO sesi_latihan
            (tanggal, waktu, jenis_latihan, repetisi, target_rep, tercapai, durasi_detik)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (
        sekarang.strftime('%Y-%m-%d'),
        sekarang.strftime('%H:%M:%S'),
        jenis_latihan,
        repetisi,
        target_rep,
        tercapai,
        durasi_detik
    ))
    conn.commit()
    conn.close()
    print(f"[DB] Sesi '{jenis_latihan}' tersimpan — {repetisi}/{target_rep} rep, {durasi_detik}s")


def tampilkan_riwayat():
    """Tampilkan riwayat latihan di terminal."""
    conn = sqlite3.connect('strokecare_history.db')
    c    = conn.cursor()

    print("\n" + "="*70)
    print("  RIWAYAT LATIHAN — StrokeCare Link")
    print("="*70)
    print(f"  {'No':<4} {'Tanggal':<12} {'Waktu':<10} {'Latihan':<18} {'Rep':<8} {'Target':<8} {'Status':<12} {'Durasi'}")
    print("-"*70)

    c.execute('SELECT * FROM sesi_latihan ORDER BY id DESC LIMIT 20')
    rows = c.fetchall()

    if not rows:
        print("  Belum ada riwayat latihan.")
    else:
        for row in rows:
            id_, tgl, wkt, latihan, rep, target, tercapai, durasi = row
            status  = "✓ Tercapai" if tercapai else "✗ Belum"
            durasi_fmt = f"{durasi//60}m {durasi%60}s"
            print(f"  {id_:<4} {tgl:<12} {wkt:<10} {latihan:<18} {rep:<8} {target:<8} {status:<12} {durasi_fmt}")

    # Evaluasi mingguan
    print("\n" + "-"*70)
    print("  EVALUASI MINGGUAN (7 hari terakhir)")
    print("-"*70)

    c.execute('''
        SELECT jenis_latihan,
               COUNT(*) as total_sesi,
               SUM(repetisi) as total_rep,
               SUM(tercapai) as sesi_berhasil,
               ROUND(AVG(durasi_detik)) as avg_durasi
        FROM sesi_latihan
        WHERE tanggal >= date('now', '-7 days')
        GROUP BY jenis_latihan
    ''')
    eval_rows = c.fetchall()

    if not eval_rows:
        print("  Belum ada data minggu ini.")
    else:
        for row in eval_rows:
            latihan, total_sesi, total_rep, berhasil, avg_dur = row
            akurasi = round((berhasil / total_sesi) * 100) if total_sesi > 0 else 0
            print(f"  Latihan      : {latihan}")
            print(f"  Total Sesi   : {total_sesi}")
            print(f"  Total Rep    : {total_rep}")
            print(f"  Keberhasilan : {berhasil}/{total_sesi} sesi ({akurasi}%)")
            print(f"  Rata Durasi  : {int(avg_dur)//60}m {int(avg_dur)%60}s")
            print()

    print("="*70 + "\n")
    conn.close()


# ─────────────────────────────────────────────
# MEDIAPIPE SETUP
# ─────────────────────────────────────────────

mp_pose    = mp.solutions.pose
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ─────────────────────────────────────────────
# SESSION CONFIG
# ─────────────────────────────────────────────

SESSION_EXERCISES = ['Opening Hand', 'Extending Elbow']
MAX_REPS          = 10
MAX_SETS          = len(SESSION_EXERCISES)

current_set       = 0
current_exercise  = SESSION_EXERCISES[current_set]
counter           = 0
session_done      = False

# Tracking waktu per set
set_start_time    = time.time()
set_durations     = []   # simpan durasi tiap set (detik)
set_reps          = []   # simpan rep tiap set


# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = (
        np.arctan2(c[1] - b[1], c[0] - b[0])
        - np.arctan2(a[1] - b[1], a[0] - b[0])
    )
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180:
        angle = 360 - angle
    return angle


def calculate_wrist_lift_angle(elbow, wrist):
    dx = wrist[0] - elbow[0]
    dy = wrist[1] - elbow[1]
    return abs(np.degrees(np.arctan2(-dy, dx)))


def get_pose_landmarks(landmarks, width, height):
    important_points = {
        'LEFT_SHOULDER': mp_pose.PoseLandmark.LEFT_SHOULDER,
        'LEFT_ELBOW':    mp_pose.PoseLandmark.LEFT_ELBOW,
        'LEFT_WRIST':    mp_pose.PoseLandmark.LEFT_WRIST,
        'LEFT_HIP':      mp_pose.PoseLandmark.LEFT_HIP,
    }
    data = {}
    for name, point in important_points.items():
        lm = landmarks[point.value]
        data[name] = (int(lm.x * width), int(lm.y * height))
    return data


def detect_open_hand(hand_landmarks):
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]
    extended = sum(
        1 for tip, pip in zip(finger_tips, finger_pips)
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y
    )
    return extended >= 3


def draw_session_complete(image, width, height):
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (width, height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)
    cv2.putText(image, 'SESSION COMPLETE!',
                (width // 2 - 220, height // 2 - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    cv2.putText(image, 'Bagus! Semua set selesai.',
                (width // 2 - 180, height // 2 + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(image, 'Data latihan telah tersimpan.',
                (width // 2 - 190, height // 2 + 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 1)
    cv2.putText(image, 'Program menutup dalam 5 detik...',
                (width // 2 - 220, height // 2 + 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
    return image


def draw_set_complete(image, width, height, next_exercise):
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (width, height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, image, 0.5, 0, image)
    cv2.putText(image, 'SET COMPLETE!',
                (width // 2 - 160, height // 2 - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
    cv2.putText(image, f'Set berikutnya: {next_exercise}',
                (width // 2 - 200, height // 2 + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(image, 'Tekan SPASI untuk lanjut',
                (width // 2 - 170, height // 2 + 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 1)
    return image


# ─────────────────────────────────────────────
# STATE PER EXERCISE
# ─────────────────────────────────────────────

elbow_stage      = None
elbow_stat       = 'Incomplete'

hand_open_count  = 0
hand_close_count = 0
hand_status      = 'Incomplete'
hand_stage       = None
HAND_STABLE_FRAMES = 5


# ─────────────────────────────────────────────
# INIT DB & KAMERA
# ─────────────────────────────────────────────

init_db()
cap = cv2.VideoCapture(0)

set_complete_shown = False
session_done_time  = None


# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────

try:
    while cap.isOpened():

        ret, frame = cap.read()
        if not ret:
            break

        image_rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pose_results = pose.process(image_rgb)
        hand_results = hands.process(image_rgb)
        image        = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        height, width, _ = image.shape

        elbow_angle     = None
        wrist_angle     = None
        movement_status = 'Incomplete'

        # ── Session selesai ──────────────────────────────────────
        if session_done:
            image = draw_session_complete(image, width, height)
            cv2.imshow('Stroke Rehabilitation System', image)
            if session_done_time and (time.time() - session_done_time) > 5:
                break
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break
            continue

        # ── Set selesai, tampilkan overlay ───────────────────────
        if set_complete_shown:
            next_ex = SESSION_EXERCISES[current_set] if current_set < MAX_SETS else '-'
            image   = draw_set_complete(image, width, height, next_ex)
            cv2.imshow('Stroke Rehabilitation System', image)
            key = cv2.waitKey(10) & 0xFF
            if key == ord(' '):
                set_complete_shown = False
                set_start_time     = time.time()   # mulai timer set baru
                elbow_stage        = None
                elbow_stat         = 'Incomplete'
                hand_open_count    = 0
                hand_close_count   = 0
                hand_status        = 'Incomplete'
                hand_stage         = None
            elif key == ord('q'):
                break
            continue

        # ── POSE DETECTION ───────────────────────────────────────
        try:
            if pose_results.pose_landmarks:
                landmarks = pose_results.pose_landmarks.landmark
                points    = get_pose_landmarks(landmarks, width, height)

                shoulder = points['LEFT_SHOULDER']
                elbow    = points['LEFT_ELBOW']
                wrist_px = points['LEFT_WRIST']
                hip      = points['LEFT_HIP']

                elbow_angle    = calculate_angle(shoulder, elbow, wrist_px)
                shoulder_angle = calculate_angle(elbow, shoulder, hip)
                wrist_angle    = calculate_wrist_lift_angle(elbow, wrist_px)

                elbow_safe    = elbow_angle < 165
                shoulder_safe = shoulder_angle < 90
                wrist_safe    = wrist_angle < 60
                pose_safe     = elbow_safe and shoulder_safe and wrist_safe
                pose_color    = (0, 255, 0) if pose_safe else (0, 0, 255)

                pose_lm_spec   = mp_drawing.DrawingSpec(color=pose_color, thickness=2, circle_radius=4)
                pose_conn_spec = mp_drawing.DrawingSpec(color=pose_color, thickness=2)

                mp_drawing.draw_landmarks(
                    image, pose_results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    pose_lm_spec, pose_conn_spec
                )

                if current_exercise == 'Extending Elbow':
                    if elbow_angle < 50:
                        elbow_stage = 'rest'
                        elbow_stat  = 'Incomplete'
                    elif elbow_angle > 140 and elbow_stage == 'rest':
                        elbow_stage = 'moved'
                        elbow_stat  = 'Complete'
                        counter    += 1
                    else:
                        elbow_stat = 'Complete' if elbow_stage == 'moved' else 'Incomplete'
                    movement_status = elbow_stat

        except Exception as e:
            print(f"[Pose Error] {e}")

        # ── HAND DETECTION ───────────────────────────────────────
        try:
            if hand_results.multi_hand_landmarks:
                for hand_landmarks in hand_results.multi_hand_landmarks:

                    hand_open_now  = detect_open_hand(hand_landmarks)
                    hand_color     = (0, 255, 0) if hand_open_now else (0, 0, 255)
                    hand_lm_spec   = mp_drawing.DrawingSpec(color=hand_color, thickness=2, circle_radius=4)
                    hand_conn_spec = mp_drawing.DrawingSpec(color=hand_color, thickness=2)

                    mp_drawing.draw_landmarks(
                        image, hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        hand_lm_spec, hand_conn_spec
                    )

                    if current_exercise == 'Opening Hand':
                        if hand_open_now:
                            hand_open_count  += 1
                            hand_close_count  = 0
                        else:
                            hand_close_count += 1
                            hand_open_count   = 0

                        if hand_stage == 'rest' and hand_open_count >= HAND_STABLE_FRAMES:
                            hand_stage  = 'moved'
                            hand_status = 'Complete'
                            counter    += 1
                        elif hand_close_count >= HAND_STABLE_FRAMES:
                            hand_stage  = 'rest'
                            hand_status = 'Incomplete'

                        movement_status = hand_status

        except Exception as e:
            print(f"[Hand Error] {e}")

        # ── Cek set selesai ──────────────────────────────────────
        if counter >= MAX_REPS:
            durasi = int(time.time() - set_start_time)

            # Simpan ke database
            simpan_sesi(
                jenis_latihan = current_exercise,
                repetisi      = counter,
                target_rep    = MAX_REPS,
                durasi_detik  = durasi
            )

            set_reps.append(counter)
            set_durations.append(durasi)

            current_set += 1
            counter      = 0

            if current_set >= MAX_SETS:
                session_done      = True
                session_done_time = time.time()
                # Tampilkan riwayat di terminal setelah session selesai
                tampilkan_riwayat()
            else:
                current_exercise   = SESSION_EXERCISES[current_set]
                set_complete_shown = True

        # ── HUD / DISPLAY ────────────────────────────────────────
        elapsed = int(time.time() - set_start_time)
        x_start = width - 340
        cv2.rectangle(image, (width - 350, 10), (width - 10, 230), (0, 0, 0), -1)

        cv2.putText(image,
                    f'Set      : {current_set + 1} / {MAX_SETS}',
                    (x_start, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.putText(image,
                    f'Exercise : {current_exercise}',
                    (x_start, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

        cv2.putText(image,
                    f'Status   : {movement_status}',
                    (x_start, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

        cv2.putText(image,
                    f'Rep      : {counter} / {MAX_REPS}',
                    (x_start, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

        cv2.putText(image,
                    f'Durasi   : {elapsed//60}m {elapsed%60}s',
                    (x_start, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        if elbow_angle is not None:
            cv2.putText(image,
                        f'Elbow    : {int(elbow_angle)}',
                        (x_start, 193), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        if wrist_angle is not None:
            cv2.putText(image,
                        f'Wrist    : {int(wrist_angle)}',
                        (x_start, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow('Stroke Rehabilitation System', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    pose.close()
    hands.close()