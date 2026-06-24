import os
import pickle
import base64
import numpy as np
import cv2
from flask import Flask, render_template, Response
from flask_socketio import SocketIO, emit

# Try to import mediapipe for face landmarks
try:
    from utils import get_face_landmarks
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

app = Flask(__name__)
app.config['SECRET_KEY'] = 'emotion-recognition-secret'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

EMOTIONS = ['HAPPY', 'SAD', 'SURPRISED']
EMOTION_COLORS = {
    'HAPPY': '#00ff88',
    'SAD': '#4488ff',
    'SURPRISED': '#ff8800',
    'UNKNOWN': '#888888'
}

model = None
model_loaded = False

def load_model():
    global model, model_loaded
    model_path = './model'
    if os.path.exists(model_path):
        try:
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            model_loaded = True
            print("✓ Model loaded successfully")
        except Exception as e:
            print(f"✗ Model load error: {e}")
            model_loaded = False
    else:
        print("⚠ No model file found at ./model — run train_model.py first")
        model_loaded = False

load_model()

@app.route('/')
def index():
    return render_template('index.html',
                           model_loaded=model_loaded,
                           mediapipe_available=MEDIAPIPE_AVAILABLE,
                           emotions=EMOTIONS)

@socketio.on('video_frame')
def handle_frame(data):
    """Receive a base64 frame from browser, run inference, emit result."""
    try:
        # Decode base64 image
        img_data = base64.b64decode(data['image'].split(',')[1])
        nparr = np.frombuffer(img_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            emit('emotion_result', {'emotion': 'UNKNOWN', 'confidence': 0, 'face_detected': False})
            return

        result = {
            'emotion': 'UNKNOWN',
            'confidence': 0,
            'face_detected': False,
            'probabilities': {}
        }

        if MEDIAPIPE_AVAILABLE and model_loaded:
            face_landmarks = get_face_landmarks(frame, draw=False, static_image_mode=False)

            if len(face_landmarks) == 1434:
                result['face_detected'] = True
                prediction = model.predict([face_landmarks])
                emotion_idx = int(prediction[0])
                result['emotion'] = EMOTIONS[emotion_idx]

                # Get probabilities if available
                if hasattr(model, 'predict_proba'):
                    probs = model.predict_proba([face_landmarks])[0]
                    result['probabilities'] = {
                        EMOTIONS[i]: round(float(p) * 100, 1)
                        for i, p in enumerate(probs)
                    }
                    result['confidence'] = round(float(max(probs)) * 100, 1)
                else:
                    result['confidence'] = 100.0
                    result['probabilities'] = {e: (100.0 if e == result['emotion'] else 0.0) for e in EMOTIONS}
            else:
                result['face_detected'] = False

        emit('emotion_result', result)

    except Exception as e:
        emit('emotion_result', {'emotion': 'ERROR', 'confidence': 0, 'face_detected': False, 'error': str(e)})

@socketio.on('connect')
def handle_connect():
    print('Client connected')
    emit('status', {
        'model_loaded': model_loaded,
        'mediapipe_available': MEDIAPIPE_AVAILABLE
    })

@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected')

if __name__ == '__main__':
    print("\n🎭 Facial Emotion Recognition — Web App")
    print("=" * 40)
    print(f"  Model loaded:       {'✓' if model_loaded else '✗'}")
    print(f"  MediaPipe:          {'✓' if MEDIAPIPE_AVAILABLE else '✗'}")
    print(f"  Emotions tracked:   {', '.join(EMOTIONS)}")
    print("=" * 40)
    print("  Open: http://localhost:5000\n")
    socketio.run(app, debug=False, host='0.0.0.0', port=5000)