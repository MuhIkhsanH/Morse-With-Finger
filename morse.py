# app.py
import cv2
import mediapipe as mp
import math
import time

# ----------------- Config -----------------
LETTER_TIMEOUT = 1.5    # detik: setelah tidak ada input -> konversi morse buffer menjadi huruf
WORD_TIMEOUT   = 2.6    # detik: jeda lebih dari ini -> anggap spasi (word gap)
MAX_HISTORY = 200       # berapa banyak karakter history yang ditampilkan

# visual settings
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Colors BGR
IDLE_COLOR  = (60, 63, 65)
HOVER_COLOR = (46, 204, 113)
CLICK_COLOR = (231, 76, 60)
TEXT_COLOR  = (230, 230, 230)
TIP_COLOR   = (255, 220, 80)

# threshold factor for hover region (relative to screen)
HOVER_FACTOR = 0.23

# Morse map
MORSE_MAP = {
    ".-":"A","-...":"B","-.-.":"C","-..":"D",".":"E","..-.":"F","--.":"G","....":"H","..":"I",
    ".---":"J","-.-":"K",".-..":"L","--":"M","-.":"N","---":"O",".--.":"P","--.-":"Q",".-.":"R",
    "...":"S","-":"T","..-":"U","...-":"V",".--":"W","-..-":"X","-.--":"Y","--..":"Z",
    "-----":"0",".----":"1","..---":"2","...--":"3","....-":"4",".....":"5","-....":"6","--...":"7","---..":"8","----.":"9",
    ".-.-.-":".","--..--":",","..--..":"?","-.-.--":"!","-....-":"-","-.--.":"(","-.--.-":")","/.":"/"
}

# ----------------- MediaPipe -----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                       min_detection_confidence=0.6, min_tracking_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

# ----------------- Camera -----------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

ret, frame = cap.read()
h_frame, w_frame = frame.shape[:2]

# button sizes (responsive)
BOX_W = int(w_frame * 0.30)
BOX_H = int(h_frame * 0.40)
MARGIN_X = int(w_frame * 0.06)

def get_boxes(w, h):
    left_x1 = MARGIN_X
    left_y1 = h//2 - BOX_H//2
    left_x2 = left_x1 + BOX_W
    left_y2 = left_y1 + BOX_H

    right_x2 = w - MARGIN_X
    right_x1 = right_x2 - BOX_W
    right_y1 = h//2 - BOX_H//2
    right_y2 = right_y1 + BOX_H

    # reset button (top-right small)
    reset_w = int(w * 0.16)
    reset_h = int(h * 0.10)
    rx2 = w - 20
    rx1 = rx2 - reset_w
    ry1 = 20
    ry2 = ry1 + reset_h

    left = (left_x1, left_y1, left_x2, left_y2)
    right = (right_x1, right_y1, right_x2, right_y2)
    reset = (rx1, ry1, rx2, ry2)
    return left, right, reset

def center_of(box):
    x1,y1,x2,y2 = box
    return ((x1+x2)//2, (y1+y2)//2)

def draw_button(img, box, label, color):
    x1,y1,x2,y2 = box
    cv2.rectangle(img, (x1,y1), (x2,y2), color, -1)
    cv2.rectangle(img, (x1,y1), (x2,y2), (40,40,40), 4)
    (tw, th), _ = cv2.getTextSize(label, FONT, 2.0, 6)
    tx = x1 + (x2-x1 - tw)//2
    ty = y1 + (y2-y1 + th)//2
    cv2.putText(img, label, (tx, ty), FONT, 2.0, (255,255,255), 6, cv2.LINE_AA)

def draw_small_button(img, box, label, color):
    x1,y1,x2,y2 = box
    cv2.rectangle(img, (x1,y1), (x2,y2), color, -1)
    cv2.rectangle(img, (x1,y1), (x2,y2), (40,40,40), 2)
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.8, 2)
    tx = x1 + (x2-x1 - tw)//2
    ty = y1 + (y2-y1 + th)//2
    cv2.putText(img, label, (tx, ty), FONT, 0.8, (255,255,255), 2, cv2.LINE_AA)

def draw_history(img, text):
    display = text[-MAX_HISTORY:]
    x, y = 30, 60
    (tw, th), _ = cv2.getTextSize(display, FONT, 1.0, 3)
    cv2.rectangle(img, (x-12, y-th-14), (x+tw+12, y+12), (0,0,0), -1)
    cv2.putText(img, display, (x, y), FONT, 1.0, TEXT_COLOR, 3, cv2.LINE_AA)

def draw_current_morse(img, morse_buf):
    txt = morse_buf if morse_buf else "_"
    (tw, th), _ = cv2.getTextSize(txt, FONT, 1.6, 4)
    x = w_frame//2 - tw//2
    y = 110
    cv2.rectangle(img, (x-14, y-th-18), (x+tw+14, y+12), (0,0,0), -1)
    cv2.putText(img, txt, (x, y), FONT, 1.6, (255,240,180), 4, cv2.LINE_AA)

print("Morse hover-only input started. Press 'q' to quit.")

# state
morse_buffer = ""      # current sequence like ".-"
output_text = ""       # decoded letters + spaces
last_input_time = None
last_symbol_time = None

# prev_inside flags for debounce (hover-only)
prev_inside_dot = False
prev_inside_dash = False
prev_inside_reset = False

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    left_box, right_box, reset_box = get_boxes(w, h)
    left_center = center_of(left_box)
    right_center = center_of(right_box)
    reset_center = center_of(reset_box)

    base = min(w,h)
    HOVER_THRESH = int(base * HOVER_FACTOR)

    # default colors
    dot_color = IDLE_COLOR
    dash_color = IDLE_COLOR
    reset_color = (80,80,80)

    index_positions = []

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # subtle landmarks
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                                   mp_draw.DrawingSpec(color=(140,140,140), thickness=2, circle_radius=2),
                                   mp_draw.DrawingSpec(color=(170,170,170), thickness=1))
            idx = hand_landmarks.landmark[8]  # index tip
            ix, iy = int(idx.x * w), int(idx.y * h)
            index_positions.append((ix, iy))
            cv2.circle(frame, (ix, iy), 8, TIP_COLOR, -1)

    active_dot = False
    active_dash = False
    active_reset = False

    if index_positions:
        min_dot = min([math.dist(p, left_center) for p in index_positions])
        min_dash = min([math.dist(p, right_center) for p in index_positions])
        min_reset = min([math.dist(p, reset_center) for p in index_positions])

        # hover color (only hover logic used)
        if min_dot < HOVER_THRESH:
            dot_color = HOVER_COLOR
            active_dot = True
        if min_dash < HOVER_THRESH:
            dash_color = HOVER_COLOR
            active_dash = True
        if min_reset < HOVER_THRESH:
            reset_color = HOVER_COLOR
            active_reset = True

    nowt = time.time()

    # register DOT on hover entry
    if active_dot and not prev_inside_dot:
        morse_buffer += "."
        last_input_time = nowt
        last_symbol_time = nowt
        prev_inside_dot = True
        dot_color = CLICK_COLOR
    # reset prev flag when hand leaves hover area (so next hover will register)
    if not active_dot and prev_inside_dot:
        prev_inside_dot = False

    # register DASH on hover entry
    if active_dash and not prev_inside_dash:
        morse_buffer += "-"
        last_input_time = nowt
        last_symbol_time = nowt
        prev_inside_dash = True
        dash_color = CLICK_COLOR
    if not active_dash and prev_inside_dash:
        prev_inside_dash = False

    # register RESET when hover entry on reset box
    if active_reset and not prev_inside_reset:
        # clear everything
        morse_buffer = ""
        output_text = ""
        last_input_time = None
        last_symbol_time = None
        prev_inside_reset = True
        reset_color = CLICK_COLOR
    if not active_reset and prev_inside_reset:
        prev_inside_reset = False

    # Draw elements
    draw_button(frame, left_box, "DOT", dot_color)
    draw_button(frame, right_box, "DASH", dash_color)
    draw_small_button(frame, reset_box, "RESET", reset_color)

    # helper lines from tip to nearest center
    for (ix,iy) in index_positions:
        d_dot = math.dist((ix,iy), left_center)
        d_dash = math.dist((ix,iy), right_center)
        d_reset = math.dist((ix,iy), reset_center)
        # draw line to nearest for clarity
        nearest = min([(d_dot,left_center),(d_dash,right_center),(d_reset,reset_center)], key=lambda x: x[0])
        cv2.line(frame, (ix,iy), nearest[1], (200,200,200), 1)

    # show current morse buffer and history
    draw_current_morse(frame, morse_buffer)
    draw_history(frame, output_text)

    # Auto-convert: convert morse_buffer to letter after idle
    if last_symbol_time is not None:
        idle = time.time() - last_symbol_time
        if morse_buffer and idle >= LETTER_TIMEOUT:
            letter = MORSE_MAP.get(morse_buffer, "?")
            output_text += letter
            morse_buffer = ""
            last_symbol_time = None
            last_input_time = time.time()

    # Word gap
    if last_input_time is not None:
        gap = time.time() - last_input_time
        if gap >= WORD_TIMEOUT:
            if len(output_text) > 0 and output_text[-1] != " ":
                output_text += " "
                last_input_time = None

    # keep history length bounded
    if len(output_text) > MAX_HISTORY:
        output_text = output_text[-MAX_HISTORY:]

    cv2.imshow("Morse Hover Input", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Final decoded text:", output_text)

