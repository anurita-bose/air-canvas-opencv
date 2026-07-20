import cv2
import numpy as np
import mediapipe as mp
from collections import deque

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)

# Initialize variables
drawing_color = (0, 0, 0)  # Default: Black
brush_thickness = 5
eraser_thickness = 50
eraser_mode = False
whiteboard = None
drawing_mask = None
prev_x, prev_y = 0, 0
undo_stack = deque(maxlen=20)
selected_color_index = 0
line_mode = False
line_start = None
finger_down = False  # Track finger down status
pause_drawing = False
points = deque(maxlen=5)  # Smoothing for recent points
selected_brush_index = 0

# Color Palette
color_palette = [
    (179, 179, 179),  # Muted Black
    (179, 102, 102),  # Muted Blue
    (102, 179, 102),  # Muted Green
    (102, 102, 179),  # Muted Red
    (102, 179, 179),  # Muted Yellow
    (179, 102, 179),  # Muted Magenta
    (179, 179, 102),  # Muted Cyan
]

# Brush Sizes
brush_sizes = [5, 10, 15, 20, 25]

# Compact top toolbar dimensions
CONTROL_MARGIN = 18
CONTROL_SIZE = 70
CONTROL_GAP = 12

# Webcam capture
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def toolbar_rect(index):
    """Return the rectangle for a compact toolbar button."""
    x = CONTROL_MARGIN + index * (CONTROL_SIZE + CONTROL_GAP)
    return (x, CONTROL_MARGIN), (x + CONTROL_SIZE, CONTROL_MARGIN + CONTROL_SIZE)

def draw_palette(whiteboard, selected_color_index, selected_brush_index):
    """Draw the muted color palette, brush sizes, and eraser button."""
    for i, color in enumerate(color_palette):
        top_left, bottom_right = toolbar_rect(i)
        cv2.rectangle(whiteboard, top_left, bottom_right, color, -1)
        border_color = (255, 255, 255) if i == selected_color_index and not eraser_mode else (0, 0, 0)
        cv2.rectangle(whiteboard, top_left, bottom_right, border_color, 3)

    for j, size in enumerate(brush_sizes):
        top_left, bottom_right = toolbar_rect(len(color_palette) + 1 + j)
        cv2.rectangle(whiteboard, top_left, bottom_right, (225, 225, 225), -1)
        cv2.circle(whiteboard, ((top_left[0] + bottom_right[0]) // 2, (top_left[1] + bottom_right[1]) // 2), size, (0, 0, 0), -1)
        border_color = (255, 255, 255) if j == selected_brush_index else (0, 0, 0)
        cv2.rectangle(whiteboard, top_left, bottom_right, border_color, 3)

    eraser_top_left, eraser_bottom_right = toolbar_rect(len(color_palette))
    eraser_color = (220, 220, 220)
    cv2.rectangle(whiteboard, eraser_top_left, eraser_bottom_right, eraser_color, -1)
    text_color = (0, 0, 0) if not eraser_mode else (255, 255, 255)
    cv2.putText(whiteboard, "Erase", (eraser_top_left[0] + 7, eraser_top_left[1] + 43),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, text_color, 1, cv2.LINE_AA)

def is_only_index_finger_up(hand_landmarks):
    """Check if only the index finger is extended."""
    finger_tips = [
        mp_hands.HandLandmark.INDEX_FINGER_TIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
        mp_hands.HandLandmark.RING_FINGER_TIP,
        mp_hands.HandLandmark.PINKY_TIP
    ]
    finger_dips = [
        mp_hands.HandLandmark.INDEX_FINGER_DIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_DIP,
        mp_hands.HandLandmark.RING_FINGER_DIP,
        mp_hands.HandLandmark.PINKY_DIP
    ]

    if hand_landmarks.landmark[finger_tips[0]].y < hand_landmarks.landmark[finger_dips[0]].y:
        for i in range(1, 4):
            if hand_landmarks.landmark[finger_tips[i]].y < hand_landmarks.landmark[finger_dips[i]].y:
                return False
        return True
    return False

def process_hand(hand_landmarks, frame, whiteboard):
    """Process hand landmarks for drawing and interaction."""
    global prev_x, prev_y, drawing_color, eraser_mode, brush_thickness, selected_color_index, line_mode, line_start, finger_down, points, selected_brush_index, drawing_mask

    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    x, y = int(index_tip.x * frame.shape[1]), int(index_tip.y * frame.shape[0])

    points.append((x, y))
    avg_x = int(np.mean([pt[0] for pt in points]))
    avg_y = int(np.mean([pt[1] for pt in points]))

    # Draw hovering pointer
    cv2.circle(frame, (avg_x, avg_y), 20, (0, 0, 255), -1)  # Red pointer
    cv2.circle(frame, (avg_x, avg_y), 5, (255, 255, 255), -1)

    if not is_only_index_finger_up(hand_landmarks):
        if finger_down:
            finger_down = False
            prev_x, prev_y = 0, 0  # Reset when finger is released
        return

    # Finger just touched down, reset previous coordinates
    if not finger_down:
        finger_down = True
        prev_x, prev_y = avg_x, avg_y
        undo_stack.append((whiteboard.copy(), drawing_mask.copy()))
        return

    # Interaction with color palette
    for i, color in enumerate(color_palette):
        top_left, bottom_right = toolbar_rect(i)
        if top_left[0] <= avg_x <= bottom_right[0] and top_left[1] <= avg_y <= bottom_right[1]:
            drawing_color = color
            selected_color_index = i
            eraser_mode = False
            return

    # Interaction with brush sizes
    for j, size in enumerate(brush_sizes):
        top_left, bottom_right = toolbar_rect(len(color_palette) + 1 + j)
        if top_left[0] <= avg_x <= bottom_right[0] and top_left[1] <= avg_y <= bottom_right[1]:
            brush_thickness = size
            selected_brush_index = j
            return

    # Interaction with eraser button
    eraser_top_left, eraser_bottom_right = toolbar_rect(len(color_palette))
    if eraser_top_left[0] <= avg_x <= eraser_bottom_right[0] and eraser_top_left[1] <= avg_y <= eraser_bottom_right[1]:
        eraser_mode = True
        selected_color_index = -1
        return

    # Drawing logic
    if finger_down:
        if eraser_mode:
            cv2.circle(whiteboard, (avg_x, avg_y), eraser_thickness, (0, 0, 0), -1)
            cv2.circle(drawing_mask, (avg_x, avg_y), eraser_thickness, 0, -1)
        else:
            if prev_x != 0 and prev_y != 0 and (abs(avg_x - prev_x) > 2 or abs(avg_y - prev_y) > 2):  # Avoid jitter
                cv2.line(whiteboard, (prev_x, prev_y), (avg_x, avg_y), drawing_color, brush_thickness)
                cv2.line(drawing_mask, (prev_x, prev_y), (avg_x, avg_y), 255, brush_thickness)
        prev_x, prev_y = avg_x, avg_y

# Main loop
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    # Hand landmarks are normalized, so tracking a smaller frame keeps drawing
    # coordinates correct while substantially reducing per-frame inference work.
    tracking_frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    rgb_frame = cv2.cvtColor(tracking_frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if whiteboard is None:
        whiteboard = np.zeros_like(frame)
        drawing_mask = np.zeros(frame.shape[:2], dtype=np.uint8)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            process_hand(hand_landmarks, frame, whiteboard)
    else:
        finger_down = False
        prev_x, prev_y = 0, 0

    translucent_frame = frame.copy()
    drawing_overlay = cv2.addWeighted(frame, 0.25, whiteboard, 0.75, 0)
    translucent_frame[drawing_mask > 0] = drawing_overlay[drawing_mask > 0]
    draw_palette(translucent_frame, selected_color_index, selected_brush_index)
    cv2.imshow("Whiteboard", translucent_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('s'):
        cv2.imwrite("drawing_output.png", translucent_frame)
        print("Drawing saved as drawing_output.png")
    if key == ord('u') and len(undo_stack) > 0:
        whiteboard, drawing_mask = undo_stack.pop()

cap.release()
cv2.destroyAllWindows()
