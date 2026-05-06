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

#Rörelsekonstanter 
CENTER_THRESH_X = 40   # Pixel-tolerans i x-led innan rörelsekommando skickas
CENTER_THRESH_Y = 40   # Pixel-tolerans i y-led innan hastighetsjustering sker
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
last_dir         = ""
last_speed       = -1
last_hand_x      = -9999
last_hand_y      = -9999
speed_level      = 3
last_status_print = 0

# Kalibreringskonstanter
calibrated       = False
CALIB_FRAMES     = 60   # Antal frames som samlas in vid kalibrering
CALIB_BOX        = 45   # Halv sidlängd (pixlar) på kalibreringsrutan
HUE_PAD          = 5    # Marginaler runt medianvärde för nyans (snäv = exakt färg krävs)
SAT_LOW_PAD      = 20
SAT_HIGH_PAD     = 15
VAL_LOW_PAD      = 25
VAL_HIGH_PAD     = 35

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
    "adjektiv":  {"words": ADJEKTIV,  "color": (0,   255,   0)},
    "substantiv":{"words": SUBSTANTIV,"color": (255, 255,   0)},
    "verb":      {"words": VERB,      "color": (0,   0,   255)},
    "pronomen":  {"words": PRONOMEN,  "color": (255, 0,   255)}
}

#  Svårighetsgrader
DIFFICULTIES = {
    "easy":   {"spawn_interval": 1.4, "speed_min": 2,  "speed_max": 4,  "max_misses": 7},
    "medium": {"spawn_interval": 1.0, "speed_min": 4,  "speed_max": 6,  "max_misses": 5},
    "hard":   {"spawn_interval": 0.5, "speed_min": 8,  "speed_max": 12, "max_misses": 3}
}


# HJÄLPFUNKTIONER


def clamp(value, low, high):
    """
    * Begränsar ett värde till ett givet intervall
    * Parametrar: value – värdet att begränsa, low – undre gräns, high – övre gräns
    * Returnerar: begränsat värde som int/float
    """
    return max(low, min(high, value))


def map_range(value, in_min, in_max, out_min, out_max):
    """
    * Mappar ett värde från ett intervall till ett annat
    * Parametrar: value – ingångsvärde, in_min/in_max – källintervall,
    *             out_min/out_max – målintervall
    * Returnerar: mappat värde som float
    """
    if in_max == in_min:
        return out_min
    return (value - in_min) * (out_max - out_min) / (in_max - in_min) + out_min


def distance(p1, p2):
    """
    * Beräknar euklidiskt avstånd mellan två punkter
    * Parametrar: p1, p2 – punkter som (x, y)-tupler
    * Returnerar: avstånd som float
    """
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def angle(a, b, c):
    """
    * Beräknar vinkeln vid punkt b i triangeln a-b-c (grader)
    * Parametrar: a, b, c – punkter som (x, y)-tupler
    * Returnerar: vinkel i grader som float
    """
    ab = distance(a, b)
    bc = distance(b, c)
    ac = distance(a, c)
    if ab == 0 or bc == 0:
        return 180
    cos_val = (ab**2 + bc**2 - ac**2) / (2 * ab * bc)
    cos_val = max(-1.0, min(1.0, cos_val))
    return math.degrees(math.acos(cos_val))



# KALIBRERINGSFUNKTIONER


def calibrate_skin(hsv_frame, cx, cy, box):
    """
    * Plockar ut HSV-pixlar från kalibreringsrutan i mitten av bilden
    * Parametrar: hsv_frame – HSV-bild, cx/cy – centrum, box – halv ruttorlek
    * Returnerar: pixel-array med form (N, 3)
    """
    h, w = hsv_frame.shape[:2]
    x1 = max(0, cx - box)
    y1 = max(0, cy - box)
    x2 = min(w, cx + box)
    y2 = min(h, cy + box)
    roi = hsv_frame[y1:y2, x1:x2]
    return roi.reshape(-1, 3)


def build_skin_range(samples):
    """
    * Beräknar och uppdaterar globala huddetekteringsgränser (LOWER_SKIN, UPPER_SKIN)
    *   baserat på insamlade HSV-pixlar. Filtrerar bort outliers med IQR-metoden.
    * Parametrar: samples – lista med HSV-pixlar som (H, S, V)-tupler
    * Returnerar: void
    """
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

    # Multiplicera med 0.2 istället för 0.5 – ger snävare intervall
    # så att bara den kalibrerade färgen detekteras
    h_std = np.std(iqr_filter(filtered[:, 0])) if len(filtered) > 1 else 3
    s_std = np.std(iqr_filter(filtered[:, 1])) if len(filtered) > 1 else 10
    v_std = np.std(iqr_filter(filtered[:, 2])) if len(filtered) > 1 else 15

    LOWER_SKIN = np.array([
        max(0,   int(np.median(iqr_filter(filtered[:, 0])) - HUE_PAD     - h_std * 0.2)),
        max(0,   int(np.median(iqr_filter(filtered[:, 1])) - SAT_LOW_PAD - s_std * 0.2)),
        max(0,   int(np.median(iqr_filter(filtered[:, 2])) - VAL_LOW_PAD - v_std * 0.2)),
    ], dtype=np.uint8)

    UPPER_SKIN = np.array([
        min(179, int(h_med + HUE_PAD      + h_std * 0.2)),
        min(255, int(s_med + SAT_HIGH_PAD + s_std * 0.2)),
        min(255, int(v_med + VAL_HIGH_PAD + v_std * 0.2)),
    ], dtype=np.uint8)

    print(f"Kalibrerad! Lower={LOWER_SKIN} Upper={UPPER_SKIN}")



# HANDDETEKTERINGSFUNKTIONER


def get_palm_center(cnt):
    """
    * Beräknar handflattans mittpunkt med bildmoment
    * Parametrar: cnt – kontur (numpy-array)
    * Returnerar: (x, y) som heltal, eller None om konturen är ogiltig
    """
    M = cv2.moments(cnt)
    if M["m00"] == 0:
        return None
    return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))


def get_two_hand_contours(mask):
    """
    * Hittar de upp till 2 största giltiga handkonturerna i masken,
    *   sorterade från vänster till höger
    * Parametrar: mask – binär mask (uint8)
    * Returnerar: lista med konturar (max 2 st)
    """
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


def count_fingers(cnt, palm):
    """
    * Räknar antal sträckta fingrar med hjälp av konvexitetsdefekter
    * Parametrar: cnt – handkontur, palm – handflattans mittpunkt (x, y)
    * Returnerar: (antal fingrar, lista med fingertoppar, lista med dalar)
    """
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

    # Ta bort dubbletter som sitter nära varandra
    unique_tips = []
    for p in fingertips:
        if all(distance(p, q) >= 25 for q in unique_tips):
            unique_tips.append(p)

    unique_tips = [t for t in unique_tips if t[1] < py + 20]
    unique_tips = sorted(unique_tips, key=lambda p: distance(p, palm), reverse=True)[:5]

    # Fallback: använd konvext skrov om inga fingertoppar hittades
    if len(unique_tips) == 0 and hull_points is not None:
        candidates = [tuple(p[0]) for p in hull_points if p[0][1] < py - 20]
        if candidates:
            farthest = max(candidates, key=lambda p: distance(p, palm))
            if distance(farthest, palm) > 60:
                unique_tips = [farthest]

    return len(unique_tips), unique_tips, valleys


def make_mask_from_frame(frame):
    """
    * Skapar en binär hudmask från en BGR-frame
    *   via suddning, HSV-konvertering och morfologiska operationer
    * Parametrar: frame – BGR-bild (numpy-array)
    * Returnerar: (hsv_frame, binär mask)
    """
    blurred = cv2.GaussianBlur(frame, (7, 7), 0)
    hsv     = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask    = cv2.inRange(hsv, LOWER_SKIN, UPPER_SKIN)
    kernel  = np.ones((5, 5), np.uint8)
    mask    = cv2.erode(mask, kernel, iterations=1)
    mask    = cv2.dilate(mask, kernel, iterations=2)
    mask    = cv2.GaussianBlur(mask, (9, 9), 0)
    _, mask_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return hsv, mask_bin


def smooth_hand_position(hist_x, hist_y, raw_x, raw_y):
    """
    * Lägger till ny råposition i historikköerna och returnerar ett jämnat medelvärde
    * Parametrar: hist_x/hist_y – deque-köer, raw_x/raw_y – ny mätpunkt
    * Returnerar: (jämnad x, jämnad y) som heltal
    """
    hist_x.append(raw_x)
    hist_y.append(raw_y)
    return int(sum(hist_x) / len(hist_x)), int(sum(hist_y) / len(hist_y))



# KALIBRERINGSGRÄNSSNITT (återanvändbar loop)


def run_calibration_frame(frame, hsv, cx, cy, counter, samples_list, window_name):
    """
    * Ritar kalibreringsgränssnitt på frame och samlar in hudpixlar.
    *   Returnerar uppdaterade räknare. Kalibrering slutförs när counter >= CALIB_FRAMES.
    * Parametrar: frame – bild att rita på, hsv – HSV-version av frame,
    *             cx/cy – bildcentrum, counter – nuvarande frame-räknare,
    *             samples_list – lista att lägga pixlar i, window_name – fönsternamn
    * Returnerar: (ny counter, ny samples_list, klar: bool)
    """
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


def open_serial():
    """
    * Öppnar seriell anslutning mot Arduino och väntar på initiering
    * Parametrar: void
    * Returnerar: serial.Serial-objekt, eller None om anslutning misslyckas
    """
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


def send_command(arduino, direction, speed, hand_x=-1, hand_y=-1):
    """
    * Skickar rörelsekommando till Arduino via seriell port,
    *   men bara om något värde faktiskt har förändrats
    * Parametrar: arduino – serial-objekt (eller None), direction – riktningssträng,
    *             speed – hastighetsnivå 1–10, hand_x/hand_y – handposition
    * Returnerar: void
    """
    global last_dir, last_speed, last_hand_x, last_hand_y

    if arduino is None:
        return

    speed = int(clamp(speed, 5, 10))
    should_send = (
        direction != last_dir or
        speed     != last_speed or
        abs(hand_x - last_hand_x) > 10 or
        abs(hand_y - last_hand_y) > 10
    )

    if should_send:
        msg = f"{direction},{speed},{hand_x},{hand_y}\n"
        try:
            arduino.write(msg.encode("utf-8"))
            arduino.flush()
            # print("Skickade:", msg.strip())
            last_dir    = direction
            last_speed  = speed
            last_hand_x = hand_x
            last_hand_y = hand_y
        except Exception as e:
            print("Seriellt fel:", e)


# MENYER


def show_start_menu():
    """
    * Visar startmenyn i helskärm och väntar på tangentbordsinmatning
    * Parametrar: void
    * Returnerar: valt läge som int (1, 2 eller 3)
    """
    cv2.namedWindow("Start", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Start", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    sw, sh = GAME_W, GAME_H
    menu   = np.zeros((sh, sw, 3), dtype=np.uint8)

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
            cv2.destroyWindow("Start"); return 1
        elif key == ord("2"):
            cv2.destroyWindow("Start"); return 2
        elif key == ord("3"):
            cv2.destroyWindow("Start"); return 3
        elif key == ord("q"):
            cv2.destroyAllWindows(); sys.exit()


def choose_word_class():
    """
    * Visar meny för val av ordklass i helskärm
    * Parametrar: void
    * Returnerar: vald ordklass som sträng, eller None om spelaren går till menyn
    """
    cv2.namedWindow("Valj ordklass", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Valj ordklass", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    screen = np.zeros((GAME_H, GAME_W, 3), dtype=np.uint8)

    key_map = {ord("1"): "adjektiv", ord("2"): "substantiv",
               ord("3"): "verb",     ord("4"): "pronomen"}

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
            cv2.destroyWindow("Valj ordklass"); return key_map[key]
        elif key == ord("m"):
            cv2.destroyWindow("Valj ordklass"); return None
        elif key == ord("q"):
            cv2.destroyAllWindows(); sys.exit()


def choose_difficulty():
    """
    * Visar meny för val av svårighetsgrad i helskärm
    * Parametrar: void
    * Returnerar: svårighetsgrad som sträng ("easy"/"medium"/"hard"),
    *             eller None om spelaren går till menyn
    """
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
            cv2.destroyWindow("Valj svarighet"); return key_map[key]
        elif key == ord("m"):
            cv2.destroyWindow("Valj svarighet"); return None
        elif key == ord("q"):
            cv2.destroyAllWindows(); sys.exit()



# ORDFUNKTIONER

def create_falling_word(target_type, difficulty):
    """
    * Skapar ett fallande ord-objekt med slumpad typ, position och hastighet.
    *   Med 70% sannolikhet är ordet av måltypen, annars en annan ordklass.
    * Parametrar: target_type – ordklass spelaren ska fånga, difficulty – svårighetsgrad
    * Returnerar: dict med text, type, x, y, speed och color
    """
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


def create_falling_word_for_player(target_type, difficulty, player):
    """
    * Skapar ett fallande ord begränsat till spelarens halva av skärmen
    * Parametrar: target_type – ordklass, difficulty – svårighetsgrad,
    *             player – spelarnummer (1 = vänster, 2 = höger)
    * Returnerar: dict (samma struktur som create_falling_word)
    """
    word = create_falling_word(target_type, difficulty)
    if player == 1:
        word["x"] = random.randint(80, GAME_W // 2 - 260)
    else:
        word["x"] = random.randint(GAME_W // 2 + 80, GAME_W - 260)
    return word


def hit_hand(word, hand_x, hand_y):
    """
    * Kontrollerar om ett ord kolliderar med en hand via AABB-test
    * Parametrar: word – ord-dict med x, y och text, hand_x/hand_y – handposition
    * Returnerar: True om kollision, annars False
    """
    if hand_x == -1 or hand_y == -1:
        return False

    text_w = max(110, len(word["text"]) * 22)
    text_h = 40

    # Beräkna avgränsningsboxar
    word_rect = (word["x"], word["y"] - text_h, word["x"] + text_w, word["y"])
    hand_rect = (hand_x - HAND_RADIUS, hand_y - HAND_RADIUS,
                 hand_x + HAND_RADIUS, hand_y + HAND_RADIUS)

    # AABB-överlappningstest
    if word_rect[2] < hand_rect[0] or word_rect[0] > hand_rect[2]:
        return False
    if word_rect[3] < hand_rect[1] or word_rect[1] > hand_rect[3]:
        return False
    return True


def update_words(words, hand1_x, hand1_y, hand2_x, hand2_y, target_type, frame):
    """
    * Uppdaterar alla ord: ritar dem, flyttar dem neråt och kontrollerar kollision.
    *   Returnerar filtrerad ordlista (ord som varken fångats eller fallit ur bild)
    *   samt antal träffar och missade målord.
    * Parametrar: words – lista med ord-dict, hand1_x/y och hand2_x/y – handpositioner,
    *             target_type – ordklass att fånga, frame – bild att rita på
    * Returnerar: (kvarvarande ord, träffar: int, missade: int, wrong_caught: bool)
    """
    remaining  = []
    hits       = 0
    misses     = 0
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


def draw_game_over(frame, score):
    """
    * Ritar "Game Over"-rutan med poäng ovanpå spelbilden
    * Parametrar: frame – bild att rita på, score – slutpoäng
    * Returnerar: void
    """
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


def open_camera():
    """
    * Öppnar kameran och ställer in upplösning
    * Parametrar: void
    * Returnerar: cv2.VideoCapture-objekt, eller None om öppning misslyckas
    """
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("Kunde inte oppna kameran.")
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap



# SPELLÄGEN


def run_mode_1():
    """
    * Kör läge 1: Arduino-styrning med handdetektering.
    *   Händernas position mappar till riktning och hastighet som skickas seriellt.
    * Parametrar: void
    * Returnerar: void (avslutas när spelaren trycker M eller Q)
    """
    global speed_level, calibrated, last_status_print

    arduino = open_serial()
    cap     = open_camera()

    if cap is None:
        if arduino is not None:
            arduino.close()
        return

    cv2.namedWindow("Result", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Result", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    prev_time      = time.time()
    x_hist_r       = deque(maxlen=MAX_HISTORY)
    y_hist_r       = deque(maxlen=MAX_HISTORY)
    center_x       = None
    center_y       = None
    calib_active   = False
    calib_counter  = 0
    calib_samples  = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Kunde inte lasa fran kameran.")
                break

            # Skriva ut anslutningsstatus en gång per 10 sek
            now = time.time()
            if now - last_status_print >= 10:
                print("Arduino:", "ANSLUTEN" if arduino is not None else "EJ ANSLUTEN")
                last_status_print = now

            frame = cv2.flip(cv2.resize(frame, (GAME_W, GAME_H)), 1)
            h_frame, w_frame = frame.shape[:2]
            cx_frame = w_frame // 2
            cy_frame = h_frame // 2

            blurred = cv2.GaussianBlur(frame, (7, 7), 0)
            hsv     = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

            # Kalibreringsfas
            if calib_active:
                calib_counter, calib_samples, done = run_calibration_frame(
                    frame, hsv, cx_frame, cy_frame,
                    calib_counter, calib_samples, "Result"
                )
                if done:
                    calib_active  = False
                    calib_counter = 0
                    calib_samples = []
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    cap.release(); cv2.destroyAllWindows()
                    if arduino: arduino.close()
                    sys.exit()
                elif key == ord("m"):
                    break
                continue

            # Hudmask och handdetektering
            mask = cv2.inRange(hsv, LOWER_SKIN, UPPER_SKIN)
            kernel = np.ones((5, 5), np.uint8)
            mask   = cv2.erode(mask, kernel, iterations=1)
            mask   = cv2.dilate(mask, kernel, iterations=2)
            mask   = cv2.GaussianBlur(mask, (9, 9), 0)
            _, mask_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

            hand_contours = get_two_hand_contours(mask_bin)

            hand_x     = -1
            hand_y     = -1
            move_text  = "STOPP"
            dir_cmd    = "S"
            finger_count = 0
            palms      = []

            for i, cnt in enumerate(hand_contours):
                color = (0, 255, 0) if i == 0 else (255, 128, 0)
                cv2.drawContours(frame, [cnt], -1, color, 2)

                palm = get_palm_center(cnt)
                if palm is not None:
                    palms.append((palm, cnt))
                    cv2.circle(frame, palm, 14, (255, 0, 255), -1)
                    label = "HAND 1" if i == 0 else "HAND 2"
                    cv2.putText(frame, label, (palm[0] + 15, palm[1]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)

                    fc, fingertips, valleys = count_fingers(cnt, palm)
                    finger_count = max(finger_count, fc)

                    for tip    in fingertips: cv2.circle(frame, tip,    10, (0, 0, 255), -1)
                    for valley in valleys:    cv2.circle(frame, valley,  7, (255, 0, 0), -1)

            if palms:
                avg_x = int(sum(p[0][0] for p in palms) / len(palms))
                avg_y = int(sum(p[0][1] for p in palms) / len(palms))
                hand_x, hand_y = smooth_hand_position(x_hist_r, y_hist_r, avg_x, avg_y)

                if center_x is not None and center_y is not None:
                    dx = hand_x - center_x
                    dy = clamp(hand_y - center_y, -MAX_DY, MAX_DY)

                    # Mappa y-avvikelse till hastighetsnivå
                    if dy < -CENTER_THRESH_Y:
                        speed_level = int(map_range(-dy, CENTER_THRESH_Y, MAX_DY, 4, 10))
                    elif dy > CENTER_THRESH_Y:
                        speed_level = int(map_range(dy, CENTER_THRESH_Y, MAX_DY, 3, 1))
                    else:
                        speed_level = 3
                    speed_level = clamp(speed_level, 1, 10)

                    # Bestäm riktning från x-avvikelse
                    if dx > CENTER_THRESH_X:
                        dir_cmd, move_text = "R", "HOGER"
                    elif dx < -CENTER_THRESH_X:
                        dir_cmd, move_text = "L", "VANSTER"
                    else:
                        dir_cmd, move_text = "S", "STOPP"

                    send_command(arduino, dir_cmd, speed_level, hand_x, hand_y)
                    cv2.line(frame, (center_x, center_y), (hand_x, hand_y), (0, 255, 255), 2)
                    cv2.putText(frame, f"dx: {dx}",          (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                    cv2.putText(frame, f"dy: {dy}",          (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                    cv2.putText(frame, f"Fart: {speed_level}",(20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                else:
                    send_command(arduino, "S", speed_level, hand_x, hand_y)
            else:
                send_command(arduino, "S", speed_level, -1, -1)

            # Rita centrummarkör
            if center_x is not None and center_y is not None:
                cv2.circle(frame, (center_x, center_y), 16, (255, 255, 0), 2)
                cv2.putText(frame, "MITT", (center_x + 18, center_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            # HUD-information
            now_fps = time.time()
            fps = 1.0 / max(1e-6, now_fps - prev_time)
            prev_time = now_fps
            calib_status = "JA" if calibrated else "NEJ - tryck k"

            cv2.putText(frame, f"Move: {move_text}",    (20,  60), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
            cv2.putText(frame, f"FPS: {fps:.1f}",       (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(frame, f"Fingrar: {finger_count}",(20,290), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(frame, f"Kalib: {calib_status}", (20, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255),  2)
            cv2.putText(frame, "M = meny   Q = avsluta   K = kalib   C = centrum",
                        (20, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow("Result", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                cap.release(); cv2.destroyAllWindows()
                if arduino: arduino.close()
                sys.exit()
            elif key == ord("m"):
                break
            elif key == ord("k"):
                calib_active  = True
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


def run_mode_2():
    """
    * Kör läge 2: Enspelarspel där spelaren fångar ord av rätt ordklass med handen.
    *   Felaktiga ordklasser ger game over; missade rätta ord räknas som missar.
    * Parametrar: void
    * Returnerar: void (avslutas när spelaren trycker M eller Q)
    """
    global calibrated

    target_type = choose_word_class()
    if target_type is None:
        return

    difficulty = choose_difficulty()
    if difficulty is None:
        return

    spawn_interval = DIFFICULTIES[difficulty]["spawn_interval"]
    max_misses     = DIFFICULTIES[difficulty]["max_misses"]

    cap = open_camera()
    if cap is None:
        return

    cv2.namedWindow("Adjektivspel", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Adjektivspel", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    x_hist_1     = deque(maxlen=MAX_HISTORY)
    x_hist_2     = deque(maxlen=MAX_HISTORY)
    calib_active  = False
    calib_counter = 0
    calib_samples = []

    score     = 0
    misses    = 0
    words     = []
    last_spawn = time.time()
    game_over = False
    hand1_x = hand1_y = hand2_x = hand2_y = -1

    try:
        while True:
            ok, cam = cap.read()
            if not ok:
                print("Kunde inte lasa fran kameran.")
                break

            cam   = cv2.flip(cv2.resize(cam, (GAME_W, GAME_H)), 1)
            frame = cam.copy()
            hsv, mask_bin = make_mask_from_frame(cam)
            cx_frame, cy_frame = cam.shape[1] // 2, cam.shape[0] // 2

            # Kalibreringsfas
            if calib_active:
                calib_counter, calib_samples, done = run_calibration_frame(
                    frame, hsv, cx_frame, cy_frame,
                    calib_counter, calib_samples, "Adjektivspel"
                )
                if done:
                    calib_active  = False
                    calib_counter = 0
                    calib_samples = []
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    cap.release(); cv2.destroyAllWindows(); sys.exit()
                elif key == ord("m"):
                    break
                continue

            # Handdetektering och jämning
            hand_contours = get_two_hand_contours(mask_bin)
            hand1_x = hand1_y = hand2_x = hand2_y = -1
            colors = [(255, 0, 255), (0, 200, 255)]
            labels = ["HAND 1", "HAND 2"]

            for i, cnt in enumerate(hand_contours):
                cv2.drawContours(frame, [cnt], -1, colors[i], 2)
                palm = get_palm_center(cnt)
                if palm is not None:
                    px, py = palm
                    if i == 0:
                        hx, hy = smooth_hand_position(x_hist_1, deque([py], maxlen=1), px, py)
                        hand1_x, hand1_y = hx, py
                    else:
                        hx, hy = smooth_hand_position(x_hist_2, deque([py], maxlen=1), px, py)
                        hand2_x, hand2_y = hx, py
                    cv2.circle(frame, (hx, py), HAND_RADIUS, colors[i], -1)
                    cv2.putText(frame, labels[i], (hx + 18, py),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, colors[i], 2)

            # Spellogik
            if not game_over:
                if time.time() - last_spawn >= spawn_interval:
                    words.append(create_falling_word(target_type, difficulty))
                    last_spawn = time.time()

                words, hits, new_misses, wrong = update_words(
                    words, hand1_x, hand1_y, hand2_x, hand2_y, target_type, frame
                )
                score  += hits
                misses += new_misses

                if wrong or misses >= max_misses:
                    game_over = True

            # HUD
            cv2.putText(frame, f"LAGE 2 - FANGA {target_type.upper()}", (20, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3)
            cv2.putText(frame, f"Poang: {score}",            (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
            cv2.putText(frame, f"Missade: {misses}/{max_misses}", (20, 165), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(frame, f"Svarighet: {difficulty.upper()}", (20, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
            cv2.putText(frame, f"FANGA: {target_type.upper()}", (GAME_W - 520, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(frame, "UNDVIK: andra ordklasser", (GAME_W - 520, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)

            kalib_color = (0, 255, 0) if calibrated else (0, 0, 255)
            kalib_text  = "Kalib: JA" if calibrated else "Kalib: NEJ - tryck K"
            cv2.putText(frame, kalib_text,  (20, GAME_H - 130), cv2.FONT_HERSHEY_SIMPLEX, 0.9, kalib_color, 2)
            cv2.putText(frame, "K=kalib  M=meny  Q=avsluta  R=spela igen",
                        (20, GAME_H - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            if game_over:
                draw_game_over(frame, score)

            cv2.imshow("Adjektivspel", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                cap.release(); cv2.destroyAllWindows(); sys.exit()
            elif key == ord("m"):
                break
            elif key == ord("k"):
                calib_active  = True
                calib_counter = 0
                calib_samples = []
            elif key == ord("r") and game_over:
                # Återställ spelstate
                score     = 0
                misses    = 0
                words     = []
                game_over = False
                last_spawn = time.time()
                hand1_x = hand1_y = hand2_x = hand2_y = -1
                x_hist_1.clear()
                x_hist_2.clear()

    finally:
        cap.release()
        cv2.destroyAllWindows()


def run_mode_3():
    """
    * Kör läge 3: Tvåspelarläge på delad skärm med tidsbegränsning.
    *   Spelare 1 är på vänster halva, spelare 2 på höger halva.
    *   Den med flest poäng när tiden tar slut vinner.
    * Parametrar: void
    * Returnerar: void (avslutas när spelaren trycker M eller Q)
    """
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
    game_over   = False
    winner_text = ""
    calib_active  = False
    calib_counter = 0
    calib_samples = []

    try:
        while True:
            ok, cam = cap.read()
            if not ok:
                print("Kunde inte lasa fran kameran.")
                break

            cam   = cv2.flip(cv2.resize(cam, (GAME_W, GAME_H)), 1)
            frame = cam.copy()
            hsv, mask_bin = make_mask_from_frame(cam)
            cx_frame, cy_frame = cam.shape[1] // 2, cam.shape[0] // 2

            # Kalibreringsfas
            if calib_active:
                calib_counter, calib_samples, done = run_calibration_frame(
                    frame, hsv, cx_frame, cy_frame,
                    calib_counter, calib_samples, "Tvaspelare"
                )
                if done:
                    calib_active  = False
                    calib_counter = 0
                    calib_samples = []
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    cap.release(); cv2.destroyAllWindows(); sys.exit()
                elif key == ord("m"):
                    break
                continue

            # Tilldela händer till rätt spelare baserat på x-position
            hand_contours = get_two_hand_contours(mask_bin)
            hand1_x = hand1_y = hand2_x = hand2_y = -1

            for cnt in hand_contours:
                palm = get_palm_center(cnt)
                if palm is None:
                    continue
                px, py = palm
                cv2.drawContours(frame, [cnt], -1, (255, 255, 255), 2)

                if px < GAME_W // 2:
                    hand1_x, hand1_y = smooth_hand_position(x_hist_1, y_hist_1, px, py)
                    cv2.circle(frame, (hand1_x, hand1_y), HAND_RADIUS, (255, 0, 255), -1)
                    cv2.putText(frame, "P1", (hand1_x + 20, hand1_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 3)
                else:
                    hand2_x, hand2_y = smooth_hand_position(x_hist_2, y_hist_2, px, py)
                    cv2.circle(frame, (hand2_x, hand2_y), HAND_RADIUS, (0, 200, 255), -1)
                    cv2.putText(frame, "P2", (hand2_x + 20, hand2_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 255), 3)

            # Tidskontroll
            time_left = max(0, TWO_PLAYER_TIME - int(time.time() - start_time))
            if time_left <= 0:
                game_over = True
                if score1 > score2:
                    winner_text = "SPELARE 1 VINNER!"
                elif score2 > score1:
                    winner_text = "SPELARE 2 VINNER!"
                else:
                    winner_text = "OVAVGJORT!"

            # Spellogik för båda spelarna
            if not game_over:
                if time.time() - last_spawn1 >= spawn_interval:
                    words1.append(create_falling_word_for_player(target_type, difficulty, 1))
                    last_spawn1 = time.time()
                if time.time() - last_spawn2 >= spawn_interval:
                    words2.append(create_falling_word_for_player(target_type, difficulty, 2))
                    last_spawn2 = time.time()

                # Uppdatera ord för spelare 1 (poäng +1 vid träff, -1 vid fel)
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

                # Uppdatera ord för spelare 2 (poäng +1 vid träff, -1 vid fel)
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

            # Rita mittlinje och HUD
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

            # Game over-skärm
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

            if key == ord("q"):
                cap.release(); cv2.destroyAllWindows(); sys.exit()
            elif key == ord("m"):
                break
            elif key == ord("k"):
                calib_active  = True
                calib_counter = 0
                calib_samples = []
            elif key == ord("r") and game_over:
                # Återställ spelstate
                score1 = score2 = 0
                words1 = []; words2 = []
                last_spawn1 = last_spawn2 = start_time = time.time()
                game_over   = False
                winner_text = ""
                x_hist_1.clear(); y_hist_1.clear()
                x_hist_2.clear(); y_hist_2.clear()

    finally:
        cap.release()
        cv2.destroyAllWindows()



# HUVUDPROGRAM


def main():
    """
    * Programmets startpunkt – visar startmenyn och dirigerar till valt spelläge
    * Parametrar: void
    * Returnerar: void
    """
    while True:
        mode = show_start_menu()
        if   mode == 1: run_mode_1()
        elif mode == 2: run_mode_2()
        elif mode == 3: run_mode_3()


if __name__ == "__main__":
    main()