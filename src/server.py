from flask import Flask, jsonify, request

from predict import load_cnn_model, predict_url

app = Flask(__name__)

# Load the trained CNN checkpoint once at startup so requests stay fast on CPU.
MODEL_BUNDLE = load_cnn_model()


@app.after_request
def add_local_cors_headers(response):
    """Allow local browser/extension requests to reach this localhost-only API."""
    # Restricting to local origins avoids exposing the endpoint to arbitrary websites.
    origin = request.headers.get("Origin", "")
    if origin.startswith("chrome-extension://") or origin.startswith("http://127.0.0.1") or origin.startswith("http://localhost"):
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "POST, GET, OPTIONS"
    return response


@app.route("/health", methods=["GET"])
def health():
    """Return service status and model readiness without opening any URLs."""
    return jsonify({"status": "ok", "model_loaded": MODEL_BUNDLE is not None}), 200


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict_endpoint():
    """Score a submitted URL string as text only; never fetch or visit the URL."""
    # Handle browser preflight OPTIONS requests cleanly for extension/fetch callers.
    if request.method == "OPTIONS":
        return ("", 204)

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON body. Expected {\"url\": \"...\"}"}), 400

    raw_url = payload.get("url")
    if not isinstance(raw_url, str) or not raw_url.strip():
        return jsonify({"error": "Field 'url' must be a non-empty string."}), 400

    # Pass strictly as text to predict_url; no HTTP requests or DNS lookups occur here.
    result = predict_url(raw_url, model_bundle=MODEL_BUNDLE)
    return jsonify(result), 200


if __name__ == "__main__":
    # Bind strictly to 127.0.0.1 (loopback) so external machines on the network cannot connect.
    app.run(host="127.0.0.1", port=5000, debug=False)