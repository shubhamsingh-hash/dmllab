import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import glob
import shutil
import uuid
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from demo import (
    continuous_mapping,
    extract_features,
    get_emotion_label,
    load_model,
    opposite_mapping,
    predict_emotions,
    transform_audio_segment,
    PROJECT_ROOT,
    SR,
    N_MFCC,
    HOP_LENGTH,
    SEGMENT_LENGTH,
)
from recommender import MusicRecommender

app = Flask(__name__)
CORS(app)

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

# Copy test_sample.wav into outputs/ for the demo button.
_src = PROJECT_ROOT / "test_sample.wav"
_dst = OUTPUTS_DIR / "test_sample.wav"
if _src.exists() and not _dst.exists():
    shutil.copy(_src, _dst)

MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_model.pkl"

model = None
recommender_obj = None

# Load model and recommender at startup — soft failures, never crash.
try:
    model = load_model()
    print("✓ Model loaded")
except FileNotFoundError as e:
    print(f"⚠ Model not found: {e}")
except Exception as e:
    print(f"⚠ Model failed to load: {e}")

try:
    recommender_obj = MusicRecommender()
    print("✓ Recommender loaded")
except Exception as e:
    print(f"⚠ Recommender failed: {e}")


def _segment_audio(y: np.ndarray, sr: int):
    """
    Yield (segment_index_1_based, start_time_s, end_time_s, y_segment) chunks.
    Uses the same segmentation logic as the demo script.
    """
    duration = librosa.get_duration(y=y, sr=sr)
    num_segments = max(1, int(np.ceil(duration / SEGMENT_LENGTH)))
    for i in range(num_segments):
        start_time = i * SEGMENT_LENGTH
        end_time = min((i + 1) * SEGMENT_LENGTH, duration)
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        y_segment = y[start_sample:end_sample]
        yield i + 1, float(start_time), float(end_time), y_segment


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify(
        {
            "model_loaded": model is not None,
            "recommender_loaded": recommender_obj is not None,
            "model_path": str(MODEL_PATH),
        }
    )


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    if model is None:
        return (
            jsonify({"error": "Model not loaded. Add random_forest_model.pkl to models/"}),
            503,
        )

    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    file = request.files["audio"]
    if not file or not getattr(file, "filename", None):
        return jsonify({"error": "No audio file provided"}), 400

    ext = Path(file.filename).suffix.lower()
    allowed = {".mp3", ".wav", ".m4a", ".flac"}
    if ext not in allowed:
        return (
            jsonify({"error": "Unsupported format. Use MP3, WAV, M4A, or FLAC."}),
            400,
        )

    session_id = str(uuid.uuid4())[:8]
    original_path = OUTPUTS_DIR / f"{session_id}_original{ext}"
    file.save(str(original_path))

    try:
        y, sr = librosa.load(str(original_path), sr=SR)

        segment_details = []
        arousal_list = []
        valence_list = []

        for seg_idx, start_s, end_s, y_segment in _segment_audio(y, sr):
            features = extract_features(y_segment, SR, N_MFCC, HOP_LENGTH)
            arousal, valence = predict_emotions(features, model)

            arousal_list.append(float(arousal))
            valence_list.append(float(valence))

            segment_details.append(
                {
                    "segment": int(seg_idx),
                    "start": float(start_s),
                    "end": float(end_s),
                    "arousal": float(arousal),
                    "valence": float(valence),
                }
            )

        avg_arousal = float(np.mean(arousal_list)) if arousal_list else 0.0
        avg_valence = float(np.mean(valence_list)) if valence_list else 0.0

        emotion_label = get_emotion_label(avg_arousal, avg_valence)

        amp_pitch, amp_tempo = continuous_mapping(avg_arousal, avg_valence)
        inv_pitch, inv_tempo = opposite_mapping(avg_arousal, avg_valence)

        return jsonify(
            {
                "session_id": session_id,
                "arousal": avg_arousal,
                "valence": avg_valence,
                "emotion_label": emotion_label,
                "num_segments": int(len(segment_details)),
                "segment_details": segment_details,
                "amplified_params": {"pitch": float(amp_pitch), "tempo": float(amp_tempo)},
                "inverted_params": {"pitch": float(inv_pitch), "tempo": float(inv_tempo)},
                "original_url": f"/outputs/{original_path.name}",
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/transform", methods=["POST"])
def api_transform():
    payload = request.get_json(silent=True) or {}
    session_id = payload.get("session_id")
    arousal = payload.get("arousal")
    valence = payload.get("valence")

    if not session_id:
        return jsonify({"error": "Session not found. Re-upload audio."}), 404

    pattern = str(OUTPUTS_DIR / f"{session_id}_original.*")
    matches = glob.glob(pattern)
    if not matches:
        return jsonify({"error": "Session not found. Re-upload audio."}), 404

    original_path = Path(matches[0])

    try:
        y, sr = librosa.load(str(original_path), sr=SR)

        amp_pitch, amp_tempo = continuous_mapping(arousal, valence)
        inv_pitch, inv_tempo = opposite_mapping(arousal, valence)

        amplified_segments = []
        inverted_segments = []

        for _, _, _, y_segment in _segment_audio(y, sr):
            y_amp = transform_audio_segment(y_segment, sr, amp_pitch, amp_tempo)
            y_inv = transform_audio_segment(y_segment, sr, inv_pitch, inv_tempo)
            amplified_segments.append(y_amp)
            inverted_segments.append(y_inv)

        y_amplified_full = np.concatenate(amplified_segments)
        y_inverted_full = np.concatenate(inverted_segments)

        amplified_path = OUTPUTS_DIR / f"{session_id}_amplified.wav"
        inverted_path = OUTPUTS_DIR / f"{session_id}_inverted.wav"

        sf.write(str(amplified_path), y_amplified_full, sr)
        sf.write(str(inverted_path), y_inverted_full, sr)

        return jsonify(
            {
                "original_url": f"/outputs/{original_path.name}",
                "amplified_url": f"/outputs/{amplified_path.name}",
                "inverted_url": f"/outputs/{inverted_path.name}",
                "amplified_params": {"pitch": float(amp_pitch), "tempo": float(amp_tempo)},
                "inverted_params": {"pitch": float(inv_pitch), "tempo": float(inv_tempo)},
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    if recommender_obj is None:
        return jsonify({"error": "Recommender unavailable. Dataset CSV missing."}), 503

    payload = request.get_json(silent=True) or {}
    arousal = payload.get("arousal")
    valence = payload.get("valence")

    try:
        df = recommender_obj.recommend(arousal, valence, n=10)

        recommendations = []
        for idx, row in df.reset_index(drop=True).iterrows():
            recommendations.append(
                {
                    "rank": int(idx + 1),
                    "song_id": row.get("track_id"),
                    "title": row.get("filename"),
                    "arousal": float(row.get("arousal")),
                    "valence": float(row.get("valence")),
                    "emotion": row.get("emotion"),
                    "similarity_pct": round(float(row.get("similarity")) * 100.0, 1),
                }
            )

        return jsonify({"recommendations": recommendations})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/outputs/<path:filename>", methods=["GET"])
def serve_output(filename: str):
    return send_from_directory(str(OUTPUTS_DIR), filename)


@app.route("/plots/<path:filename>", methods=["GET"])
def serve_plot(filename: str):
    return send_from_directory(str(PROJECT_ROOT / "plots"), filename)


@app.route("/api/plots", methods=["GET"])
def list_plots():
    plots = [
        {"name": "Arousal vs Valence Scatter", "url": "/plots/arousal_vs_valence_scatter.png"},
        {"name": "Arousal & Valence Distribution", "url": "/plots/arousal_valence_histograms.png"},
        {"name": "Feature Correlation Heatmap", "url": "/plots/correlation_heatmap.png"},
        {"name": "MFCC 1 Distribution", "url": "/plots/mfcc_1_distribution.png"},
    ]
    return jsonify({"plots": plots})


if __name__ == "__main__":
    app.run(debug=True, port=5000)

