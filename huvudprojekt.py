"""
* Name: Handspel med ordklasser
* Author: Isac Faraj
* Date: 2026-05-06
* Description: Detta program använder en webbkamera för att detektera händer via
*              huddetektering i HSV-färgrymden. Spelaren styr ett spel med sin hand
*              och kan välja mellan tre lägen: Arduino-styrning, fånga ordklasser,
*              och tvåspelarläge. Kalibrering av hudton stöds för bättre detektering.
"""

# Inkludera bibliotek
import cv2
import numpy as np
from collections import deque
import time
import serial
import math
import sys
import random

# Kamerakonstanter
CAM_INDEX    = 0       # Kameraindex (0 = standard webbkamera)
MAX_HISTORY  = 6       # Antal frames för glidande medelvärde av handposition

# Rörelsekonstanter
CENTER_THRESH_X = 40     # Pixel-tolerans i x-led innan rörelsekommando skickas
CENTER_THRESH_Y = 40     # Pixel-tolerans i y-led innan hastighetsjustering sker
MIN_HAND_AREA   = 3000   # Minsta konturarea för att räknas som en hand
MAX_HAND_AREA   = 120000 # Största konturarea för att räknas som en hand
MAX_DY          = 200    # Max tillåten y-avvikelse för hastighetsmappning

# Seriekommunikation
SERIAL_PORT = "COM3"   # Seriell port för Arduino
BAUD_RATE   = 9600     # Baudhastighet för seriell kommunikation

# Huddetekteringsgränser (HSV)
LOWER_SKIN = np.array([0,  25,  60],  dtype=np.uint8)
UPPER_SKIN = np.array([20, 180, 255], dtype=np.uint8)

# Globala tillståndsvariabler
last_dir          = ""
last_speed        = -1
last_hand_x       = -9999
last_hand_y       = -9999
speed_level       = 3
last_status_print = 0

# Kalibreringskonstanter
calibrated   = False
CALIB_FRAMES = 60   # Antal frames som samlas in vid kalibrering
CALIB_BOX    = 45   # Halv sidlängd (pixlar) på kalibreringsrutan
HUE_PAD      = 5    # Marginaler runt medianvärde för nyans
SAT_LOW_PAD  = 20
SAT_HIGH_PAD = 15
VAL_LOW_PAD  = 25
VAL_HIGH_PAD = 35

# Spelkonstanter
GAME_W          = 1920  # Spelplanens bredd i pixlar
GAME_H          = 1080  # Spelplanens höjd i pixlar
HAND_RADIUS     = 30    # Radie för handcirkelns kollisionsyta
TWO_PLAYER_TIME = 60    # Tid i sekunder för tvåspelarläget

# Ordlistor
ADJEKTIV = [
    "snabb", "glad", "stor", "liten", "vacker", "smart",
    "varm", "kall", "stark", "svag", "gul", "gron",
    "rod", "lang", "kort", "rolig", "snall", "tyst"
]

SUBSTANTIV = [
    "hund", "katt", "bil", "hus", "stol", "bok",
    "boll", "blomma", "dator", "fagel", "bord", "trad",
    "glass", "sko", "vaska", "penna", "sol", "manne"
]

VERB = [
    "springa", "hoppa", "ata", "sova", "skriva", "lasa",
    "prata", "spela", "ga", "simma", "dricka", "sjunga",
    "dansa", "jobba", "bygga", "kora", "kasta", "rita"
]

PRONOMEN = [
    "jag", "du", "han", "hon", "den", "det",
    "vi", "ni", "de", "mig", "dig", "oss",
    "er", "honom", "henne", "dem"
]

# Ordgruppsstruktur med färger
WORD_GROUPS = {
    "adjektiv":   {"words": ADJEKTIV,   "color": (0,   255,   0)},
    "substantiv": {"words": SUBSTANTIV, "color": (255, 255,   0)},
    "verb":       {"words": VERB,       "color": (0,   0,   255)},
    "pronomen":   {"words": PRONOMEN,   "color": (255, 0,   255)}
}

# Svårighetsgrader
DIFFICULTIES = {
    "easy":   {"spawn_interval": 1.4, "speed_min": 2,  "speed_max": 4,  "max_misses": 7},
    "medium": {"spawn_interval": 1.0, "speed_min": 4,  "speed_max": 6,  "max_misses": 5},
    "hard":   {"spawn_interval": 0.5, "speed_min": 8,  "speed_max": 12, "max_misses": 3}
}


# HJÄLPFUNKTIONER

# ---------------------------------------------------------
# Function: clamp
# Description:
# Begränsar ett värde till ett givet intervall.
#
# Parameters:
# - value -> värdet som ska begränsas
# - low   -> lägsta tillåtna värde
# - high  -> högsta tillåtna värde
#
# Returns:
# - Ett värde inom intervallet [low, high]
# ---------------------------------------------------------

def clamp(value, low, high):
    return max(low, min(high, value))


# ---------------------------------------------------------
# Function: map_range
# Description:
# Mappar ett värde från ett intervall till ett annat.
#
# Parameters:
# - value   -> värdet som ska mappas
# - in_min  -> minsta värde i ursprungsintervallet
# - in_max  -> största värde i ursprungsintervallet
# - out_min -> minsta värde i målintervallet
# - out_max -> största värde i målintervallet
#
# Returns:
# - Ett nytt mappat värde
# ---------------------------------------------------------

def map_range(value, in_min, in_max, out_min, out_max):

    if in_max == in_min:
        return out_min
    return (value - in_min) * (out_max - out_min) / (in_max - in_min) + out_min


# ---------------------------------------------------------
# Function: distance
# Description:
# Beräknar avståndet mellan två punkter.
#
# Parameters:
# - p1 -> första punkten som tuple (x, y)
# - p2 -> andra punkten som tuple (x, y)
#
# Returns:
# - Avståndet mellan punkterna som float
# ---------------------------------------------------------

def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])



# ---------------------------------------------------------
# Function: angle
# Description:
# Beräknar vinkeln vid punkt b i triangeln a-b-c.
#
# Parameters:
# - a -> första punkten
# - b -> mittpunkten där vinkeln beräknas
# - c -> tredje punkten
#
# Returns:
# - Vinkeln i grader
# ---------------------------------------------------------
def angle(a, b, c):
    ab = distance(a, b)
    bc = distance(b, c)
    ac = distance(a, c)
    if ab == 0 or bc == 0:
        return 180
    cos_val = (ab**2 + bc**2 - ac**2) / (2 * ab * bc)
    cos_val = max(-1.0, min(1.0, cos_val))
    return math.degrees(math.acos(cos_val))


# ---------------------------------------------------------
# Function: handle_keys
# Description:
# Hanterar tangenttryckningar i spelet.
#
# Parameters:
# - key       -> tangent från cv2.waitKey()
# - cap       -> kameraobjekt
# - arduino   -> Arduino-objekt
# - game_over -> True om spelet är slut
#
# Returns:
# - "menu"      -> tillbaka till menyn
# - "calibrate" -> starta kalibrering
# - "restart"   -> starta om spelet
# - None        -> ingen handling
# ---------------------------------------------------------
def handle_keys(key, cap=None, arduino=None, game_over=False):
    if key == ord("q"):
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        if arduino is not None:
            try:
                arduino.close()
            except Exception:
                pass
        sys.exit()

    if key == ord("m"):
        return "menu"

    if key == ord("k"):
        return "calibrate"

    if key == ord("r") and game_over:
        return "restart"

    return None


# KALIBRERINGSFUNKTIONER

# ---------------------------------------------------------
# Function: calibrate_skin
# Description:
# Hämtar HSV-pixlar från kalibreringsrutan.
#
# Parameters:
# - hsv_frame -> bilden i HSV-format
# - cx        -> mitten x
# - cy        -> mitten y
# - box       -> rutans storlek
#
# Returns:
# - Array med HSV-pixlar
# ---------------------------------------------------------
def calibrate_skin(hsv_frame, cx, cy, box):
    h, w = hsv_frame.shape[:2]
    x1 = max(0, cx - box)
    y1 = max(0, cy - box)
    x2 = min(w, cx + box)
    y2 = min(h, cy + box)
    roi = hsv_frame[y1:y2, x1:x2]
    return roi.reshape(-1, 3)


# ---------------------------------------------------------
# Function: build_skin_range
# Description:
# Beräknar nya HSV-gränser för huddetektering.
#
# Parameters:
# - samples -> lista med HSV-pixlar
#
# Returns:
# - None
# ---------------------------------------------------------
def build_skin_range(samples):
    global LOWER_SKIN, UPPER_SKIN

    samples = np.array(samples, dtype=np.float32)
    skin_mask = (samples[:, 1] > 20) & (samples[:, 2] > 50) & (samples[:, 0] < 25)
    filtered = samples[skin_mask]

    if len(filtered) < 50:
        print("Varning: fa hudpixlar i rutan – forsok igen med battre ljus.")
        filtered = samples

    h_med = np.median(filtered[:, 0])
    s_med = np.median(filtered[:, 1])
    v_med = np.median(filtered[:, 2])

    def iqr_filter(col):
        q25, q75 = np.percentile(col, 25), np.percentile(col, 75)
        iqr = q75 - q25
        return col[(col >= q25 - 1.5 * iqr) & (col <= q75 + 1.5 * iqr)]

    h_std = np.std(iqr_filter(filtered[:, 0])) if len(filtered) > 1 else 3
    s_std = np.std(iqr_filter(filtered[:, 1])) if len(filtered) > 1 else 10
    v_std = np.std(iqr_filter(filtered[:, 2])) if len(filtered) > 1 else 15

    LOWER_SKIN = np.array([
        max(0, int(np.median(iqr_filter(filtered[:, 0])) - HUE_PAD - h_std * 0.2)),
        max(0, int(np.median(iqr_filter(filtered[:, 1])) - SAT_LOW_PAD - s_std * 0.2)),
        max(0, int(np.median(iqr_filter(filtered[:, 2])) - VAL_LOW_PAD - v_std * 0.2)),
    ], dtype=np.uint8)

    UPPER_SKIN = np.array([
        min(179, int(h_med + HUE_PAD + h_std * 0.2)),
        min(255, int(s_med + SAT_HIGH_PAD + s_std * 0.2)),
        min(255, int(v_med + VAL_HIGH_PAD + v_std * 0.2)),
    ], dtype=np.uint8)

    print(f"Kalibrerad! Lower={LOWER_SKIN} Upper={UPPER_SKIN}")


# HANDDETEKTERINGSFUNKTIONER


# ---------------------------------------------------------
# Function: get_palm_center
# Description:
# Beräknar handflattans mittpunkt från en kontur.
#
# Parameters:
# - cnt -> handkontur
#
# Returns:
# - (x, y) -> handens mittpunkt
# - None   -> ogiltig kontur
# ---------------------------------------------------------
def get_palm_center(cnt):
    M = cv2.moments(cnt)
    if M["m00"] == 0:
        return None
    return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))



# ---------------------------------------------------------
# Function: get_two_hand_contours
# Description:
# Hittar de två största handkonturerna i masken.
#
# Parameters:
# - mask -> binär hudmask
#
# Returns:
# - Lista med handkonturer
# ---------------------------------------------------------
def get_two_hand_contours(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if MIN_HAND_AREA < area < MAX_HAND_AREA:
            palm = get_palm_center(cnt)
            if palm is not None:
                valid.append((area, cnt, palm))

    valid.sort(key=lambda x: x[0], reverse=True)
    valid = valid[:2]
    valid.sort(key=lambda x: x[2][0])
    return [cnt for _, cnt, _ in valid]


# ---------------------------------------------------------
# Function: count_fingers
# Description:
# Räknar antal synliga fingrar.
#
# Parameters:
# - cnt  -> handkontur
# - palm -> handens mittpunkt
#
# Returns:
# - antal fingrar
# - fingertoppar
# - dalar mellan fingrar
# ---------------------------------------------------------
def count_fingers(cnt, palm):
    hull_indices = cv2.convexHull(cnt, returnPoints=False)
    hull_points  = cv2.convexHull(cnt, returnPoints=True)

    if hull_indices is None or len(hull_indices) < 4:
        return 0, [], []

    defects = cv2.convexityDefects(cnt, hull_indices)
    if defects is None:
        return 0, hull_points, []

    px, py = palm
    fingertips = []
    valleys    = []

    for i in range(defects.shape[0]):
        s, e, f, d = defects[i, 0]
        start = tuple(cnt[s][0])
        end   = tuple(cnt[e][0])
        far   = tuple(cnt[f][0])
        ang   = angle(start, far, end)
        depth = d / 256.0

        if ang < 90 and depth > 15:
            valleys.append(far)
            fingertips.append(start)
            fingertips.append(end)

    unique_tips = []
    for p in fingertips:
        if all(distance(p, q) >= 25 for q in unique_tips):
            unique_tips.append(p)

    unique_tips = [t for t in unique_tips if t[1] < py + 20]
    unique_tips = sorted(unique_tips, key=lambda p: distance(p, palm), reverse=True)[:5]

    if len(unique_tips) == 0 and hull_points is not None:
        candidates = [tuple(p[0]) for p in hull_points if p[0][1] < py - 20]
        if candidates:
            farthest = max(candidates, key=lambda p: distance(p, palm))
            if distance(farthest, palm) > 60:
                unique_tips = [farthest]

    return len(unique_tips), unique_tips, valleys



# ---------------------------------------------------------
# Function: make_mask_from_frame
# Description:
# Skapar en binär hudmask från kamerabilden.
#
# Parameters:
# - frame -> kamerabild
#
# Returns:
# - hsv      -> bilden i HSV-format
# - mask_bin -> binär hudmask
# ---------------------------------------------------------
def make_mask_from_frame(frame):
    blurred = cv2.GaussianBlur(frame, (7, 7), 0)
    hsv     = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask    = cv2.inRange(hsv, LOWER_SKIN, UPPER_SKIN)
    kernel  = np.ones((5, 5), np.uint8)
    mask    = cv2.erode(mask, kernel, iterations=1)
    mask    = cv2.dilate(mask, kernel, iterations=2)
    mask    = cv2.GaussianBlur(mask, (9, 9), 0)
    _, mask_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return hsv, mask_bin

# ---------------------------------------------------------
# Function: smooth_hand_position
# Description:
# Jämnar ut handens position med medelvärde.
#
# Parameters:
# - hist_x -> historik för x-positioner
# - hist_y -> historik för y-positioner
# - raw_x  -> ny x-position
# - raw_y  -> ny y-position
#
# Returns:
# - jämnad x-position
# - jämnad y-position
# ---------------------------------------------------------
def smooth_hand_position(hist_x, hist_y, raw_x, raw_y):
    hist_x.append(raw_x)
    hist_y.append(raw_y)
    return int(sum(hist_x) / len(hist_x)), int(sum(hist_y) / len(hist_y))


# ---------------------------------------------------------
# Function: detect_hands
# Description:
# Detekterar upp till två händer och ritar dem på bilden.
# Funktionen kan användas i både enspelarläge och
# tvåspelarläge.
#
# Parameters:
# - frame          -> bilden som ska ritas på
# - mask_bin       -> binär hudmask
# - x_hist_1       -> historik för hand/spelare 1 x-positioner
# - y_hist_1       -> historik för hand/spelare 1 y-positioner
# - x_hist_2       -> historik för hand/spelare 2 x-positioner
# - y_hist_2       -> historik för hand/spelare 2 y-positioner
# - split_players  -> True om vänster hand är P1 och höger hand är P2
# - show_labels    -> True om HAND 1/HAND 2 eller P1/P2 ska visas
# - show_fingers   -> True om fingertoppar ska räknas och ritas
#
# Returns:
# - Dictionary med handpositioner och finger_count
# ---------------------------------------------------------
def detect_hands(frame, mask_bin, x_hist_1, y_hist_1=None, x_hist_2=None, y_hist_2=None,
                 split_players=False, show_labels=True, show_fingers=False):
    
    hand_contours = get_two_hand_contours(mask_bin)

    result = {
        "hand1_x": -1,
        "hand1_y": -1,
        "hand2_x": -1,
        "hand2_y": -1,
        "finger_count": 0,
        "palms": []
    }

    colors = [(255, 0, 255), (0, 200, 255)]

    for i, cnt in enumerate(hand_contours):
        palm = get_palm_center(cnt)
        if palm is None:
            continue

        px, py = palm
        result["palms"].append((palm, cnt))

        if split_players:
            is_player_1 = px < GAME_W // 2
        else:
            is_player_1 = i == 0

        if is_player_1:
            hist_x = x_hist_1
            hist_y = y_hist_1 if y_hist_1 is not None else deque([py], maxlen=1)
            color = colors[0]
            label = "P1" if split_players else "HAND 1"
            hx, hy = smooth_hand_position(hist_x, hist_y, px, py)
            result["hand1_x"], result["hand1_y"] = hx, hy
        else:
            if x_hist_2 is None:
                continue
            hist_x = x_hist_2
            hist_y = y_hist_2 if y_hist_2 is not None else deque([py], maxlen=1)
            color = colors[1]
            label = "P2" if split_players else "HAND 2"
            hx, hy = smooth_hand_position(hist_x, hist_y, px, py)
            result["hand2_x"], result["hand2_y"] = hx, hy

        cv2.drawContours(frame, [cnt], -1, color, 2)
        cv2.circle(frame, (hx, hy), HAND_RADIUS, color, -1)

        if show_labels:
            cv2.putText(frame, label, (hx + 18, hy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        if show_fingers:
            fc, fingertips, valleys = count_fingers(cnt, palm)
            result["finger_count"] = max(result["finger_count"], fc)

            for tip in fingertips:
                cv2.circle(frame, tip, 10, (0, 0, 255), -1)
            for valley in valleys:
                cv2.circle(frame, valley, 7, (255, 0, 0), -1)

    return result


# KALIBRERINGSGRÄNSSNITT



# ---------------------------------------------------------
# Function: run_calibration_frame
# Description:
# Ritar kalibreringsgränssnittet på bilden och samlar in
# hudpixlar från kalibreringsrutan.
#
# Parameters:
# - frame        -> bilden som ska ritas på
# - hsv          -> samma bild konverterad till HSV-format
# - cx           -> x-koordinat för bildens centrum
# - cy           -> y-koordinat för bildens centrum
# - counter      -> antal frames som redan har samlats in
# - samples_list -> lista där HSV-pixlar sparas
# - window_name  -> namnet på OpenCV-fönstret
#
# Returns:
# - counter      -> uppdaterad frame-räknare
# - samples_list -> uppdaterad lista med hudpixlar
# - done         -> True om kalibreringen är klar, annars False
# ---------------------------------------------------------
def run_calibration_frame(frame, hsv, cx, cy, counter, samples_list, window_name):
    global calibrated

    samples = calibrate_skin(hsv, cx, cy, CALIB_BOX)
    samples_list.extend(samples.tolist())
    counter += 1
    progress = int((counter / CALIB_FRAMES) * 100)

    cv2.rectangle(frame,
                  (cx - CALIB_BOX, cy - CALIB_BOX),
                  (cx + CALIB_BOX, cy + CALIB_BOX),
                  (255, 0, 255), 4)
    cv2.putText(frame, "HALL HANDEN I RUTAN",
                (cx - 320, cy - 100), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    cv2.putText(frame, f"KALIBRERAR {progress}%",
                (cx - 220, cy + 100), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)

    cv2.imshow(window_name, frame)

    done = counter >= CALIB_FRAMES
    if done:
        build_skin_range(samples_list)
        calibrated = True
        print("Kalibrering klar!")

    return counter, samples_list, done


# SERIEKOMMUNIKATION


# ---------------------------------------------------------
# Function: open_serial
# Description:
# Öppnar seriell anslutning till Arduino.
#
# Parameters:
# - None
#
# Returns:
# - arduino -> Serial-objekt om anslutningen lyckas
# - None    -> om anslutningen misslyckas
# ---------------------------------------------------------
def open_serial():
    print("Forsöker oppna serial pa", SERIAL_PORT)
    try:
        arduino = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        time.sleep(2)
        arduino.reset_input_buffer()
        arduino.reset_output_buffer()
        print(f"Ansluten till Arduino pa {SERIAL_PORT}")
        return arduino
    except Exception as e:
        print(f"Kunde inte oppna seriell port {SERIAL_PORT}: {e}")
        return None



# ---------------------------------------------------------
# Function: send_command
# Description:
# Skickar rörelsekommando till Arduino via seriell port.
# Kommandot skickas bara om riktning, hastighet eller
# handposition har ändrats.
#
# Parameters:
# - arduino   -> Serial-objektet som är kopplat till Arduino
# - direction -> riktning, till exempel "L", "R" eller "S"
# - speed     -> hastighetsnivå
# - hand_x    -> handens x-position
# - hand_y    -> handens y-position
#
# Returns:
# - None
# ---------------------------------------------------------
def send_command(arduino, direction, speed, hand_x=-1, hand_y=-1):

    global last_dir, last_speed, last_hand_x, last_hand_y

    if arduino is None:
        return

    speed = int(clamp(speed, 5, 10))
    should_send = (
        direction != last_dir or
        speed != last_speed or
        abs(hand_x - last_hand_x) > 10 or
        abs(hand_y - last_hand_y) > 10
    )

    if should_send:
        msg = f"{direction},{speed},{hand_x},{hand_y}\n"
        try:
            arduino.write(msg.encode("utf-8"))
            arduino.flush()
            last_dir    = direction
            last_speed  = speed
            last_hand_x = hand_x
            last_hand_y = hand_y
        except Exception as e:
            print("Seriellt fel:", e)


# MENYER


# ---------------------------------------------------------
# Function: show_start_menu
# Description:
# Visar startmenyn i helskärm där spelaren väljer spelläge.
#
# Parameters:
# - None
#
# Returns:
# - 1 -> Arduino-styrning
# - 2 -> fånga ordklasser
# - 3 -> tvåspelarläge
# ---------------------------------------------------------
def show_start_menu():
    cv2.namedWindow("Start", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Start", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    sw, sh = GAME_W, GAME_H
    menu = np.zeros((sh, sw, 3), dtype=np.uint8)

    while True:
        menu[:] = (25, 25, 25)
        cv2.putText(menu, "VALJ SPEL", (sw // 2 - 180, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)

        options = [
            (230, "1 = DITT VANLIGA OLED / OPENCV-SPEL", (0, 255, 255)),
            (430, "2 = FANGA ORDKLASSER MED HANDEN",      (0, 255, 0)),
            (630, "3 = TVASPELARE - DELAD SKARM",         (255, 0, 255)),
        ]

        for y_box, text, color in options:
            cv2.rectangle(menu, (200, y_box), (sw - 200, y_box + 150), (255, 255, 255), 2)
            cv2.putText(menu, text, (240, y_box + 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)

        cv2.putText(menu, "Tryck 1, 2 eller 3 for att valja", (sw // 2 - 350, 880),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        cv2.putText(menu, "Tryck Q for att avsluta", (sw // 2 - 220, 940),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 180, 180), 2)

        cv2.imshow("Start", menu)
        key = cv2.waitKey(30) & 0xFF

        if key == ord("1"):
            cv2.destroyWindow("Start")
            return 1
        elif key == ord("2"):
            cv2.destroyWindow("Start")
            return 2
        elif key == ord("3"):
            cv2.destroyWindow("Start")
            return 3
        elif key == ord("q"):
            cv2.destroyAllWindows()
            sys.exit()



# ---------------------------------------------------------
# Function: choose_word_class
# Description:
# Visar meny där spelaren väljer vilken ordklass som ska
# fångas i spelet.
#
# Parameters:
# - None
#
# Returns:
# - "adjektiv"   -> spelaren valde adjektiv
# - "substantiv" -> spelaren valde substantiv
# - "verb"       -> spelaren valde verb
# - "pronomen"   -> spelaren valde pronomen
# - None         -> spelaren valde att gå tillbaka till menyn
# ---------------------------------------------------------
def choose_word_class():
    cv2.namedWindow("Valj ordklass", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Valj ordklass", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    screen = np.zeros((GAME_H, GAME_W, 3), dtype=np.uint8)

    key_map = {
        ord("1"): "adjektiv",
        ord("2"): "substantiv",
        ord("3"): "verb",
        ord("4"): "pronomen"
    }

    options = [
        ("1 = ADJEKTIV",   (0,   255,   0)),
        ("2 = SUBSTANTIV", (255, 255,   0)),
        ("3 = VERB",       (0,   0,   255)),
        ("4 = PRONOMEN",   (255, 0,   255)),
    ]

    while True:
        screen[:] = (20, 20, 20)
        cv2.putText(screen, "VALJ ORDKLASS", (GAME_W // 2 - 260, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 4)

        y = 280
        for text, color in options:
            cv2.rectangle(screen, (300, y - 60), (GAME_W - 300, y + 30), (255, 255, 255), 2)
            cv2.putText(screen, text, (360, y), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)
            y += 150

        cv2.putText(screen, "Tryck 1, 2, 3 eller 4", (GAME_W // 2 - 250, GAME_H - 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
        cv2.putText(screen, "Tryck M for meny eller Q for att avsluta",
                    (GAME_W // 2 - 330, GAME_H - 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 180, 180), 2)

        cv2.imshow("Valj ordklass", screen)
        key = cv2.waitKey(30) & 0xFF

        if key in key_map:
            cv2.destroyWindow("Valj ordklass")
            return key_map[key]
        elif key == ord("m"):
            cv2.destroyWindow("Valj ordklass")
            return None
        elif key == ord("q"):
            cv2.destroyAllWindows()
            sys.exit()



# ---------------------------------------------------------
# Function: choose_difficulty
# Description:
# Visar meny där spelaren väljer svårighetsgrad.
#
# Parameters:
# - None
#
# Returns:
# - "easy"   -> lätt svårighetsgrad
# - "medium" -> medel svårighetsgrad
# - "hard"   -> svår svårighetsgrad
# - None     -> spelaren valde att gå tillbaka till menyn
# ---------------------------------------------------------
def choose_difficulty():
    cv2.namedWindow("Valj svarighet", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Valj svarighet", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    screen = np.zeros((GAME_H, GAME_W, 3), dtype=np.uint8)

    key_map = {ord("1"): "easy", ord("2"): "medium", ord("3"): "hard"}

    options = [
        ("1 = EASY",   (0,   255,   0)),
        ("2 = MEDIUM", (0,   255, 255)),
        ("3 = HARD",   (0,   0,   255)),
    ]

    while True:
        screen[:] = (20, 20, 20)
        cv2.putText(screen, "VALJ SVARIGHETSGRAD", (GAME_W // 2 - 380, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)

        y = 320
        for text, color in options:
            cv2.rectangle(screen, (350, y - 60), (GAME_W - 350, y + 30), (255, 255, 255), 2)
            cv2.putText(screen, text, (650, y), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)
            y += 170

        cv2.putText(screen, "Tryck 1, 2 eller 3", (GAME_W // 2 - 180, GAME_H - 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
        cv2.putText(screen, "Tryck M for meny eller Q for att avsluta",
                    (GAME_W // 2 - 330, GAME_H - 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 180, 180), 2)

        cv2.imshow("Valj svarighet", screen)
        key = cv2.waitKey(30) & 0xFF

        if key in key_map:
            cv2.destroyWindow("Valj svarighet")
            return key_map[key]
        elif key == ord("m"):
            cv2.destroyWindow("Valj svarighet")
            return None
        elif key == ord("q"):
            cv2.destroyAllWindows()
            sys.exit()


# ORDFUNKTIONER


# ---------------------------------------------------------
# Function: create_falling_word
# Description:
# Skapar ett fallande ord med slumpad ordklass, text,
# position, hastighet och färg.
#
# Parameters:
# - target_type -> ordklassen som spelaren ska fånga
# - difficulty  -> vald svårighetsgrad
#
# Returns:
# - word -> dictionary med text, type, x, y, speed och color
# ---------------------------------------------------------
def create_falling_word(target_type, difficulty):
    word_type = target_type if random.random() < 0.7 else random.choice(
        [k for k in WORD_GROUPS if k != target_type]
    )

    return {
        "text":  random.choice(WORD_GROUPS[word_type]["words"]),
        "type":  word_type,
        "x":     random.randint(80, GAME_W - 220),
        "y":     -30,
        "speed": random.uniform(DIFFICULTIES[difficulty]["speed_min"],
                                DIFFICULTIES[difficulty]["speed_max"]),
        "color": WORD_GROUPS[word_type]["color"]
    }



# ---------------------------------------------------------
# Function: create_falling_word_for_player
# Description:
# Skapar ett fallande ord som placeras på rätt spelares
# skärmhalva.
#
# Parameters:
# - target_type -> ordklassen som spelaren ska fånga
# - difficulty  -> vald svårighetsgrad
# - player      -> 1 för vänster spelare, 2 för höger spelare
#
# Returns:
# - word -> dictionary med information om det fallande ordet
# ---------------------------------------------------------
def create_falling_word_for_player(target_type, difficulty, player):
    word = create_falling_word(target_type, difficulty)
    if player == 1:
        word["x"] = random.randint(80, GAME_W // 2 - 260)
    else:
        word["x"] = random.randint(GAME_W // 2 + 80, GAME_W - 260)
    return word



# ---------------------------------------------------------
# Function: hit_hand
# Description:
# Kontrollerar om ett fallande ord kolliderar med handen.
#
# Parameters:
# - word   -> dictionary med ordets text och position
# - hand_x -> handens x-position
# - hand_y -> handens y-position
#
# Returns:
# - True  -> ordet träffar handen
# - False -> ordet träffar inte handen
# ---------------------------------------------------------
def hit_hand(word, hand_x, hand_y):
    if hand_x == -1 or hand_y == -1:
        return False

    text_w = max(110, len(word["text"]) * 22)
    text_h = 40

    word_rect = (word["x"], word["y"] - text_h, word["x"] + text_w, word["y"])
    hand_rect = (hand_x - HAND_RADIUS, hand_y - HAND_RADIUS,
                 hand_x + HAND_RADIUS, hand_y + HAND_RADIUS)

    if word_rect[2] < hand_rect[0] or word_rect[0] > hand_rect[2]:
        return False
    if word_rect[3] < hand_rect[1] or word_rect[1] > hand_rect[3]:
        return False
    return True


# ---------------------------------------------------------
# Function: update_words
# Description:
# Uppdaterar alla fallande ord i enspelarläget.
# Funktionen flyttar orden, ritar dem, kontrollerar kollision
# och räknar träffar, missar och fel fångade ord.
#
# Parameters:
# - words       -> lista med fallande ord
# - hand1_x     -> hand 1 x-position
# - hand1_y     -> hand 1 y-position
# - hand2_x     -> hand 2 x-position
# - hand2_y     -> hand 2 y-position
# - target_type -> ordklassen som spelaren ska fånga
# - frame       -> bilden som orden ritas på
#
# Returns:
# - remaining    -> lista med ord som fortfarande är kvar
# - hits         -> antal rätt fångade ord
# - misses       -> antal missade rätta ord
# - wrong_caught -> True om fel ord fångades, annars False
# ---------------------------------------------------------
def update_words(words, hand1_x, hand1_y, hand2_x, hand2_y, target_type, frame):
    remaining = []
    hits = 0
    misses = 0
    wrong_caught = False

    for word in words:
        word["y"] += word["speed"]
        cv2.putText(frame, word["text"], (word["x"], int(word["y"])),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, word["color"], 3)

        caught = hit_hand(word, hand1_x, hand1_y) or hit_hand(word, hand2_x, hand2_y)

        if caught:
            if word["type"] == target_type:
                hits += 1
            else:
                wrong_caught = True
        elif word["y"] > GAME_H:
            if word["type"] == target_type:
                misses += 1
        else:
            remaining.append(word)

    return remaining, hits, misses, wrong_caught


# ---------------------------------------------------------
# Function: draw_game_over
# Description:
# Ritar Game Over-rutan ovanpå spelbilden och visar poäng.
#
# Parameters:
# - frame -> bilden som Game Over-rutan ska ritas på
# - score -> spelarens slutpoäng
#
# Returns:
# - None
# ---------------------------------------------------------
def draw_game_over(frame, score):
    overlay = frame.copy()
    cv2.rectangle(overlay,
                  (GAME_W // 2 - 500, GAME_H // 2 - 220),
                  (GAME_W // 2 + 500, GAME_H // 2 + 220),
                  (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    cv2.putText(frame, "GAME OVER",
                (GAME_W // 2 - 240, GAME_H // 2 - 80),
                cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 255), 5)
    cv2.putText(frame, f"POANG: {score}",
                (GAME_W // 2 - 130, GAME_H // 2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    cv2.putText(frame, "R = spela igen   M = meny",
                (GAME_W // 2 - 280, GAME_H // 2 + 120),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 0), 2)


# ---------------------------------------------------------
# Function: open_camera
# Description:
# Öppnar webbkameran och ställer in upplösningen.
#
# Parameters:
# - None
#
# Returns:
# - cap  -> kameraobjekt om kameran öppnas
# - None -> om kameran inte kunde öppnas
# ---------------------------------------------------------
def open_camera():
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("Kunde inte oppna kameran.")
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


# SPELLÄGEN

# ---------------------------------------------------------
# Function: run_mode_1
# Description:
# Kör spelläge 1 där handens position används för att
# styra Arduino via seriell kommunikation.
#
# Parameters:
# - None
#
# Returns:
# - None
# ---------------------------------------------------------
def run_mode_1():
    global speed_level, calibrated, last_status_print

    arduino = open_serial()
    cap = open_camera()

    if cap is None:
        if arduino is not None:
            arduino.close()
        return

    cv2.namedWindow("Result", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Result", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    prev_time = time.time()
    x_hist_r = deque(maxlen=MAX_HISTORY)
    y_hist_r = deque(maxlen=MAX_HISTORY)
    center_x = None
    center_y = None
    calib_active = False
    calib_counter = 0
    calib_samples = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Kunde inte lasa fran kameran.")
                break

            now = time.time()
            if now - last_status_print >= 10:
                print("Arduino:", "ANSLUTEN" if arduino is not None else "EJ ANSLUTEN")
                last_status_print = now

            frame = cv2.flip(cv2.resize(frame, (GAME_W, GAME_H)), 1)
            hsv, mask_bin = make_mask_from_frame(frame)
            cx_frame = GAME_W // 2
            cy_frame = GAME_H // 2

            if calib_active:
                calib_counter, calib_samples, done = run_calibration_frame(
                    frame, hsv, cx_frame, cy_frame,
                    calib_counter, calib_samples, "Result"
                )
                if done:
                    calib_active = False
                    calib_counter = 0
                    calib_samples = []

                key = cv2.waitKey(1) & 0xFF
                action = handle_keys(key, cap=cap, arduino=arduino)
                if action == "menu":
                    break
                continue

            hand_data = detect_hands(
                frame,
                mask_bin,
                x_hist_r,
                y_hist_r,
                show_labels=True,
                show_fingers=True
            )

            hand_x = hand_data["hand1_x"]
            hand_y = hand_data["hand1_y"]
            finger_count = hand_data["finger_count"]
            move_text = "STOPP"
            dir_cmd = "S"

            if hand_x != -1 and hand_y != -1:
                if center_x is not None and center_y is not None:
                    dx = hand_x - center_x
                    dy = clamp(hand_y - center_y, -MAX_DY, MAX_DY)

                    if dy < -CENTER_THRESH_Y:
                        speed_level = int(map_range(-dy, CENTER_THRESH_Y, MAX_DY, 4, 10))
                    elif dy > CENTER_THRESH_Y:
                        speed_level = int(map_range(dy, CENTER_THRESH_Y, MAX_DY, 3, 1))
                    else:
                        speed_level = 3

                    speed_level = clamp(speed_level, 1, 10)

                    if dx > CENTER_THRESH_X:
                        dir_cmd, move_text = "R", "HOGER"
                    elif dx < -CENTER_THRESH_X:
                        dir_cmd, move_text = "L", "VANSTER"
                    else:
                        dir_cmd, move_text = "S", "STOPP"

                    send_command(arduino, dir_cmd, speed_level, hand_x, hand_y)
                    cv2.line(frame, (center_x, center_y), (hand_x, hand_y), (0, 255, 255), 2)
                    cv2.putText(frame, f"dx: {dx}", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                    cv2.putText(frame, f"dy: {dy}", (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                    cv2.putText(frame, f"Fart: {speed_level}", (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                else:
                    send_command(arduino, "S", speed_level, hand_x, hand_y)
            else:
                send_command(arduino, "S", speed_level, -1, -1)

            if center_x is not None and center_y is not None:
                cv2.circle(frame, (center_x, center_y), 16, (255, 255, 0), 2)
                cv2.putText(frame, "MITT", (center_x + 18, center_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            now_fps = time.time()
            fps = 1.0 / max(1e-6, now_fps - prev_time)
            prev_time = now_fps
            calib_status = "JA" if calibrated else "NEJ - tryck k"

            cv2.putText(frame, f"Move: {move_text}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
            cv2.putText(frame, f"FPS: {fps:.1f}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(frame, f"Fingrar: {finger_count}", (20, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(frame, f"Kalib: {calib_status}", (20, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
            cv2.putText(frame, "M = meny   Q = avsluta   K = kalib   C = centrum",
                        (20, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow("Result", frame)
            key = cv2.waitKey(1) & 0xFF
            action = handle_keys(key, cap=cap, arduino=arduino)

            if action == "menu":
                break
            elif action == "calibrate":
                calib_active = True
                calib_counter = 0
                calib_samples = []
                print("Kalibrering startad...")
            elif key == ord("c") and hand_x != -1 and hand_y != -1:
                center_x, center_y = hand_x, hand_y
                print("Center satt till:", center_x, center_y)

    finally:
        cap.release()
        cv2.destroyAllWindows()
        if arduino is not None:
            try:
                arduino.close()
            except Exception:
                pass


# ---------------------------------------------------------
# Function: run_mode_2
# Description:
# Kör spelläge 2 där spelaren fångar ord från rätt ordklass
# med handen och undviker fel ordklasser.
#
# Parameters:
# - None
#
# Returns:
# - None
# ---------------------------------------------------------
def run_mode_2():
    global calibrated

    target_type = choose_word_class()
    if target_type is None:
        return

    difficulty = choose_difficulty()
    if difficulty is None:
        return

    spawn_interval = DIFFICULTIES[difficulty]["spawn_interval"]
    max_misses = DIFFICULTIES[difficulty]["max_misses"]

    cap = open_camera()
    if cap is None:
        return

    cv2.namedWindow("Adjektivspel", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Adjektivspel", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    x_hist_1 = deque(maxlen=MAX_HISTORY)
    x_hist_2 = deque(maxlen=MAX_HISTORY)
    calib_active = False
    calib_counter = 0
    calib_samples = []

    score = 0
    misses = 0
    words = []
    last_spawn = time.time()
    game_over = False
    hand1_x = hand1_y = hand2_x = hand2_y = -1

    try:
        while True:
            ok, cam = cap.read()
            if not ok:
                print("Kunde inte lasa fran kameran.")
                break

            cam = cv2.flip(cv2.resize(cam, (GAME_W, GAME_H)), 1)
            frame = cam.copy()
            hsv, mask_bin = make_mask_from_frame(cam)
            cx_frame, cy_frame = GAME_W // 2, GAME_H // 2

            if calib_active:
                calib_counter, calib_samples, done = run_calibration_frame(
                    frame, hsv, cx_frame, cy_frame,
                    calib_counter, calib_samples, "Adjektivspel"
                )
                if done:
                    calib_active = False
                    calib_counter = 0
                    calib_samples = []

                key = cv2.waitKey(1) & 0xFF
                action = handle_keys(key, cap=cap, game_over=game_over)
                if action == "menu":
                    break
                continue

            hand_data = detect_hands(
                frame,
                mask_bin,
                x_hist_1,
                None,
                x_hist_2,
                None,
                split_players=False,
                show_labels=True,
                show_fingers=False
            )

            hand1_x = hand_data["hand1_x"]
            hand1_y = hand_data["hand1_y"]
            hand2_x = hand_data["hand2_x"]
            hand2_y = hand_data["hand2_y"]

            if not game_over:
                if time.time() - last_spawn >= spawn_interval:
                    words.append(create_falling_word(target_type, difficulty))
                    last_spawn = time.time()

                words, hits, new_misses, wrong = update_words(
                    words, hand1_x, hand1_y, hand2_x, hand2_y, target_type, frame
                )
                score += hits
                misses += new_misses

                if wrong or misses >= max_misses:
                    game_over = True

            cv2.putText(frame, f"LAGE 2 - FANGA {target_type.upper()}", (20, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3)
            cv2.putText(frame, f"Poang: {score}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
            cv2.putText(frame, f"Missade: {misses}/{max_misses}", (20, 165), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(frame, f"Svarighet: {difficulty.upper()}", (20, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
            cv2.putText(frame, f"FANGA: {target_type.upper()}", (GAME_W - 520, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(frame, "UNDVIK: andra ordklasser", (GAME_W - 520, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)

            kalib_color = (0, 255, 0) if calibrated else (0, 0, 255)
            kalib_text = "Kalib: JA" if calibrated else "Kalib: NEJ - tryck K"
            cv2.putText(frame, kalib_text, (20, GAME_H - 130), cv2.FONT_HERSHEY_SIMPLEX, 0.9, kalib_color, 2)
            cv2.putText(frame, "K=kalib  M=meny  Q=avsluta  R=spela igen",
                        (20, GAME_H - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            if game_over:
                draw_game_over(frame, score)

            cv2.imshow("Adjektivspel", frame)
            key = cv2.waitKey(1) & 0xFF
            action = handle_keys(key, cap=cap, game_over=game_over)

            if action == "menu":
                break
            elif action == "calibrate":
                calib_active = True
                calib_counter = 0
                calib_samples = []
            elif action == "restart":
                score = 0
                misses = 0
                words = []
                game_over = False
                last_spawn = time.time()
                hand1_x = hand1_y = hand2_x = hand2_y = -1
                x_hist_1.clear()
                x_hist_2.clear()

    finally:
        cap.release()
        cv2.destroyAllWindows()



# ---------------------------------------------------------
# Function: run_mode_3
# Description:
# Kör spelläge 3, ett tvåspelarläge med delad skärm.
# Spelare 1 använder vänster sida och spelare 2 höger sida.
#
# Parameters:
# - None
#
# Returns:
# - None
# ---------------------------------------------------------
def run_mode_3():
    global calibrated

    target_type = choose_word_class()
    if target_type is None:
        return

    difficulty = choose_difficulty()
    if difficulty is None:
        return

    spawn_interval = DIFFICULTIES[difficulty]["spawn_interval"]

    cap = open_camera()
    if cap is None:
        return

    cv2.namedWindow("Tvaspelare", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Tvaspelare", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    x_hist_1 = deque(maxlen=MAX_HISTORY)
    y_hist_1 = deque(maxlen=MAX_HISTORY)
    x_hist_2 = deque(maxlen=MAX_HISTORY)
    y_hist_2 = deque(maxlen=MAX_HISTORY)

    score1 = score2 = 0
    words1 = []
    words2 = []
    last_spawn1 = last_spawn2 = start_time = time.time()
    game_over = False
    winner_text = ""
    calib_active = False
    calib_counter = 0
    calib_samples = []

    try:
        while True:
            ok, cam = cap.read()
            if not ok:
                print("Kunde inte lasa fran kameran.")
                break

            cam = cv2.flip(cv2.resize(cam, (GAME_W, GAME_H)), 1)
            frame = cam.copy()
            hsv, mask_bin = make_mask_from_frame(cam)
            cx_frame, cy_frame = GAME_W // 2, GAME_H // 2

            if calib_active:
                calib_counter, calib_samples, done = run_calibration_frame(
                    frame, hsv, cx_frame, cy_frame,
                    calib_counter, calib_samples, "Tvaspelare"
                )
                if done:
                    calib_active = False
                    calib_counter = 0
                    calib_samples = []

                key = cv2.waitKey(1) & 0xFF
                action = handle_keys(key, cap=cap, game_over=game_over)
                if action == "menu":
                    break
                continue

            hand_data = detect_hands(
                frame,
                mask_bin,
                x_hist_1,
                y_hist_1,
                x_hist_2,
                y_hist_2,
                split_players=True,
                show_labels=True,
                show_fingers=False
            )

            hand1_x = hand_data["hand1_x"]
            hand1_y = hand_data["hand1_y"]
            hand2_x = hand_data["hand2_x"]
            hand2_y = hand_data["hand2_y"]

            time_left = max(0, TWO_PLAYER_TIME - int(time.time() - start_time))
            if time_left <= 0:
                game_over = True
                if score1 > score2:
                    winner_text = "SPELARE 1 VINNER!"
                elif score2 > score1:
                    winner_text = "SPELARE 2 VINNER!"
                else:
                    winner_text = "OVAVGJORT!"

            if not game_over:
                if time.time() - last_spawn1 >= spawn_interval:
                    words1.append(create_falling_word_for_player(target_type, difficulty, 1))
                    last_spawn1 = time.time()

                if time.time() - last_spawn2 >= spawn_interval:
                    words2.append(create_falling_word_for_player(target_type, difficulty, 2))
                    last_spawn2 = time.time()

                new_words1 = []
                for word in words1:
                    word["y"] += word["speed"]
                    cv2.putText(frame, word["text"], (word["x"], int(word["y"])),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.1, word["color"], 3)
                    if hit_hand(word, hand1_x, hand1_y):
                        score1 += 1 if word["type"] == target_type else -1
                    elif word["y"] <= GAME_H:
                        new_words1.append(word)
                words1 = new_words1

                new_words2 = []
                for word in words2:
                    word["y"] += word["speed"]
                    cv2.putText(frame, word["text"], (word["x"], int(word["y"])),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.1, word["color"], 3)
                    if hit_hand(word, hand2_x, hand2_y):
                        score2 += 1 if word["type"] == target_type else -1
                    elif word["y"] <= GAME_H:
                        new_words2.append(word)
                words2 = new_words2

            cv2.line(frame, (GAME_W // 2, 0), (GAME_W // 2, GAME_H), (255, 255, 255), 4)

            cv2.putText(frame, f"SPELARE 1: {score1}", (40, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
            cv2.putText(frame, f"SPELARE 2: {score2}", (GAME_W // 2 + 40, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
            cv2.putText(frame, f"TID: {time_left}", (GAME_W // 2 - 100, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)
            cv2.putText(frame, f"FANGA: {target_type.upper()}", (GAME_W // 2 - 220, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
            cv2.putText(frame, "P1 VANSTER SIDA", (40, GAME_H - 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)
            cv2.putText(frame, "P2 HOGER SIDA", (GAME_W // 2 + 40, GAME_H - 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
            cv2.putText(frame, "K=kalib  R=spela igen  M=meny  Q=avsluta",
                        (GAME_W // 2 - 360, GAME_H - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            if game_over:
                overlay = frame.copy()
                cv2.rectangle(overlay,
                              (GAME_W // 2 - 520, GAME_H // 2 - 220),
                              (GAME_W // 2 + 520, GAME_H // 2 + 220),
                              (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
                cv2.putText(frame, winner_text,
                            (GAME_W // 2 - 330, GAME_H // 2 - 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.7, (0, 255, 255), 4)
                cv2.putText(frame, f"P1: {score1}   P2: {score2}",
                            (GAME_W // 2 - 230, GAME_H // 2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
                cv2.putText(frame, "R = spela igen   M = meny",
                            (GAME_W // 2 - 280, GAME_H // 2 + 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 0), 2)

            cv2.imshow("Tvaspelare", frame)
            key = cv2.waitKey(1) & 0xFF
            action = handle_keys(key, cap=cap, game_over=game_over)

            if action == "menu":
                break
            elif action == "calibrate":
                calib_active = True
                calib_counter = 0
                calib_samples = []
            elif action == "restart":
                score1 = score2 = 0
                words1 = []
                words2 = []
                last_spawn1 = last_spawn2 = start_time = time.time()
                game_over = False
                winner_text = ""
                x_hist_1.clear()
                y_hist_1.clear()
                x_hist_2.clear()
                y_hist_2.clear()

    finally:
        cap.release()
        cv2.destroyAllWindows()


# HUVUDPROGRAM

# ---------------------------------------------------------
# Function: main
# Description:
# Programmets startpunkt. Visar startmenyn och skickar
# spelaren vidare till valt spelläge.
#
# Parameters:
# - None
#
# Returns:
# - None
# ---------------------------------------------------------
def main():
    while True:
        mode = show_start_menu()
        if mode == 1:
            run_mode_1()
        elif mode == 2:
            run_mode_2()
        elif mode == 3:
            run_mode_3()


if __name__ == "__main__":
    main()
