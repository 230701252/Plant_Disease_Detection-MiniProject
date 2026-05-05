# ==============================
# 🔹 1. IMPORTS
# ==============================
from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import joblib
import base64
from datetime import datetime
from skimage.feature import graycomatrix, graycoprops

# ==============================
# 🔹 2. APP INITIALIZATION
# ==============================
app = Flask(__name__)
CORS(app, supports_credentials=True)

@app.after_request
def add_cors_headers(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,POST,OPTIONS')
    return response

@app.route("/")
def home():
    return "Backend Running"

# ==============================
# 🔹 3. LOAD MODEL
# ==============================
model = joblib.load("plant_model.pkl")

# ==============================
# 🔹 4. GLOBAL STORAGE
# ==============================
history_data = []

# ==============================
# 🔹 5. HELPER FUNCTIONS
# ==============================

def get_severity(ratio):
    if ratio < 0.3:
        return "Low"
    elif ratio < 0.6:
        return "Medium"
    else:
        return "High"

# 🔥 IMPROVED FEATURE + SEGMENTATION
def extract_features(image):

    image = cv2.resize(image, (224, 224))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # -------- Color Features --------
    mean_r = np.mean(image[:,:,2])
    mean_g = np.mean(image[:,:,1])
    mean_b = np.mean(image[:,:,0])

    # ==============================
    # 🔥 IMPROVED SEGMENTATION
    # ==============================

    # Detect healthy green
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([90, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)

    # Infected = NOT green
    mask = cv2.bitwise_not(green_mask)

    # Noise removal
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Smooth edges
    mask = cv2.GaussianBlur(mask, (5,5), 0)

    # -------- Infected Area --------
    leaf_pixels = np.sum(green_mask>0)+np.sum(mask > 0)
    if leaf_pixels == 0:
        severity=0
    else:
        severity=np.sum(mask>0)/leaf_pixels
    

    # -------- Texture Features --------
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    glcm = graycomatrix(gray, [1], [0], 256, symmetric=True, normed=True)

    contrast = graycoprops(glcm, 'contrast')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]

    # -------- Shape Feature --------
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    num_spots = len(contours)

    features = [
        mean_r,
        mean_g,
        mean_b,
        contrast,
        energy,
        homogeneity,
        severity,
        num_spots
    ]

    return features, severity, mask


def encode(img):
    _, buffer = cv2.imencode('.jpg', img)
    return base64.b64encode(buffer).decode()

# ==============================
# 🔹 6. ROUTES
# ==============================

@app.route("/stats", methods=["GET"])
def stats():
    total = len(history_data)
    healthy_count = sum(1 for h in history_data if h["disease"] == "Healthy")
    healthy_rate = (healthy_count / total * 100) if total > 0 else 0
    last = history_data[-1] if total > 0 else None

    return jsonify({
        "total_scans": total,
        "last_prediction": last["disease"] if last else "None",
        "last_confidence": last["confidence"] if last else 0,
        "healthy_rate": round(healthy_rate, 2)
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["file"]

        if file.filename == "":
            return jsonify({"error": "Empty file"}), 400

        npimg = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

        if image is None:
            return jsonify({"error": "Invalid image"}), 400

        # Extract features
        features, severity_ratio, mask = extract_features(image)

        # Prediction
        prediction = model.predict([features])[0]
        confidence = max(model.predict_proba([features])[0]) * 100

        severity = get_severity(severity_ratio)

        # Resize mask back
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
        mask = mask.astype(np.uint8)

        # ==============================
        # 🔥 VISUAL IMPROVEMENT (RED OVERLAY)
        # ==============================

        binary_mask = mask

        # 2️⃣ Red overlay (user-friendly)
        overlay = image.copy()
        overlay[mask > 0] = [0, 0, 255]  # red infected
        visual = cv2.addWeighted(overlay, 0.5, image, 0.5, 0)

        # 3️⃣ Segmented infected only
        segmented = cv2.bitwise_and(image, image, mask=mask)


        # Save history
        history_data.append({
            "id": len(history_data) + 1,
            "disease": prediction,
            "confidence": round(confidence, 2),
            "date": datetime.now().strftime("%Y-%m-%d")
        })

        return jsonify({
    "disease": prediction,
    "confidence": round(confidence, 2),
    "severity": severity,
    "infection_percentage": round(severity_ratio * 100, 2),

    "mask": encode(binary_mask), # ⚪ binary
    "visual": encode(visual), # 🔴 overlay
    "segmented": encode(segmented)
})

    except Exception as e:
        print("ERROR:", str(e))
        return jsonify({"error": str(e)}), 500


@app.route("/history", methods=["GET"])
def get_history():
    return jsonify(history_data)


# ==============================
# 🔹 7. RUN APP
# ==============================
if __name__ == "__main__":
    app.run(debug=True)