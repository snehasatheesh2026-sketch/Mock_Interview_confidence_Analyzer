import cv2
import mediapipe as mp
import time
from collections import deque


mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

face_mesh = mp_face.FaceMesh(refine_landmarks=True)
hands = mp_hands.Hands(max_num_hands=2)


questions = [
    "Tell me about yourself",
    "Explain your MediaPipe project",
    "What challenges did you face?",
    "Why should we hire you?"
]

question_index = 0
question_start_time = time.time()
QUESTION_TIME = 7


confidence_history = []
face_history = []
hand_history = []
tension_history = []

 
expression_buffer = deque(maxlen=15)
repeat_penalty = 0

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    
    face_result = face_mesh.process(rgb)
    face_score = 50
    current_expression = "neutral"

    if face_result.multi_face_landmarks:
        for face in face_result.multi_face_landmarks:
            mp_draw.draw_landmarks(frame, face, mp_face.FACEMESH_TESSELATION)

            left_mouth = face.landmark[61]
            right_mouth = face.landmark[291]
            upper_lip = face.landmark[13]
            lower_lip = face.landmark[14]

            mouth_width = abs(right_mouth.x - left_mouth.x)
            mouth_height = abs(lower_lip.y - upper_lip.y)

            if mouth_width > 0.08 and mouth_height > 0.03:
                current_expression = "smile"
                face_score = 80
            elif mouth_height < 0.015:
                current_expression = "tense"
                face_score = 40
            else:
                current_expression = "neutral"
                face_score = 60

    
    expression_buffer.append(current_expression)

    if expression_buffer.count(current_expression) > 10:
        repeat_penalty += 2
    else:
        repeat_penalty = max(0, repeat_penalty - 1)

    tension_score = repeat_penalty
    face_score = max(0, face_score - repeat_penalty)

    face_history.append(face_score)
    tension_history.append(tension_score)

    
    hand_result = hands.process(rgb)
    hand_penalty = 0

    if hand_result.multi_hand_landmarks:
        for hand in hand_result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            wrist = hand.landmark[0]
            index_tip = hand.landmark[8]
            middle_tip = hand.landmark[12]
            ring_tip = hand.landmark[16]
            pinky_tip = hand.landmark[20]

            if (abs(index_tip.y - wrist.y) < 0.05 and
                abs(middle_tip.y - wrist.y) < 0.05 and
                abs(ring_tip.y - wrist.y) < 0.05 and
                abs(pinky_tip.y - wrist.y) < 0.05):
                hand_penalty += 15
            else:
                hand_penalty += 5

    hand_history.append(hand_penalty)

    
    confidence = int(face_score - hand_penalty)
    confidence = max(0, min(100, confidence))
    confidence_history.append(confidence)

    
    if confidence > 75:
        feedback = "Excellent confidence "
    elif confidence > 55:
        feedback = "Good, but relax facial tension"
    else:
        feedback = "Reduce tension & control hand gestures"

    
    if time.time() - question_start_time > QUESTION_TIME:
        question_index += 1
        question_start_time = time.time()

    if question_index < len(questions):
        cv2.putText(frame, f"Q: {questions[question_index]}",
                    (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    else:
        cv2.putText(frame, "INTERVIEW OVER - Press Q",
                    (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)


    cv2.putText(frame, f"Expression: {current_expression}",
                (30, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"Confidence: {confidence}",
                (30, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    cv2.putText(frame, feedback,
                (30, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("Mock Interview System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

avg_confidence = sum(confidence_history) / len(confidence_history)
avg_face = sum(face_history) / len(face_history)
avg_hand = sum(hand_history) / len(hand_history)
avg_tension = sum(tension_history) / len(tension_history)

print("\n🎤 MOCK INTERVIEW FINAL REPORT")
print("-" * 40)
print(f"Overall Confidence Score : {avg_confidence:.2f}/100")
print(f"Facial Expression Score  : {avg_face:.2f}")
print(f"Hand Gesture Penalty     : {avg_hand:.2f}")
print(f"Facial Tension Level     : {avg_tension:.2f}")

print("\n CONFIDENCE LEVEL:")
if avg_confidence >= 75:
    print("Level : EXCELLENT ")
elif avg_confidence >= 60:
    print("Level : GOOD ")
elif avg_confidence >= 45:
    print("Level : AVERAGE ")
else:
    print("Level : POOR ")

print("\n IMPROVEMENT SUGGESTIONS:")
if avg_hand > 10:
    print("- Reduce excessive hand movements")
if avg_tension > 8:
    print("- Relax facial muscles and avoid frozen expressions")
if avg_hand <= 10 and avg_tension <= 8:
    print("- Maintain your current confidence and body language")
