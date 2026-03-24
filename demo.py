"""
Musical Emotion Recognition & Transformation - Demo Script
Demonstrates the complete pipeline: emotion detection → audio transformation
"""

import os
import sys
import numpy as np
import librosa
import soundfile as sf
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Configuration
SR = 22050
N_MFCC = 13
HOP_LENGTH = 512
SEGMENT_LENGTH = 10  # seconds

# Get the project root directory
PROJECT_ROOT = Path(__file__).parent

def load_model():
    """Load the trained Random Forest model"""
    model_path = PROJECT_ROOT / "models" / "random_forest_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    model = joblib.load(model_path)
    print(f"✓ Loaded model from {model_path}")
    return model

def extract_features(y_segment, sr=SR, n_mfcc=N_MFCC, hop_length=HOP_LENGTH):
    """Extract audio features (MFCCs + spectral contrast)"""
    mfccs = librosa.feature.mfcc(y=y_segment, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length)
    mfccs_mean = mfccs.mean(axis=1)
    spectral_contrast = librosa.feature.spectral_contrast(y=y_segment, sr=sr)
    spectral_contrast_mean = spectral_contrast.mean(axis=1)
    features_vector = np.concatenate([mfccs_mean, spectral_contrast_mean])
    return features_vector

def predict_emotions(features, model):
    """Predict arousal and valence from audio features"""
    prediction = model.predict(features.reshape(1, -1))
    arousal, valence = prediction[0]
    # Clip to 0-1 range
    arousal = np.clip(arousal, 0, 1)
    valence = np.clip(valence, 0, 1)
    return arousal, valence

def get_emotion_label(arousal, valence):
    """Convert arousal/valence to human-readable emotion"""
    emotions = {
        (True, True): "Excited/Happy 😊",
        (True, False): "Angry/Frustrated 😠",
        (False, True): "Content/Calm 😌",
        (False, False): "Sad/Depressed 😢"
    }
    high_arousal = arousal > 0.5
    high_valence = valence > 0.5
    return emotions[(high_arousal, high_valence)]

def continuous_mapping(arousal, valence):
    """Map emotions to audio transformations (normal)"""
    pitch_shift = 6 * (valence - 0.5)  # [-3, +3] semitones
    time_stretch = 1 + 0.4 * (arousal - 0.5)  # [0.8, 1.2]
    return pitch_shift, time_stretch

def opposite_mapping(arousal, valence):
    """Map emotions to opposite transformations"""
    pitch_shift = -6 * (valence - 0.5)
    time_stretch = 1 - 0.4 * (arousal - 0.5)
    return pitch_shift, time_stretch

def transform_audio_segment(y_segment, sr, pitch_shift, time_stretch):
    """Apply pitch shift and time stretch to audio"""
    # Pitch shift (in semitones)
    y_shifted = librosa.effects.pitch_shift(y_segment, sr=sr, n_steps=pitch_shift)
    # Time stretch
    y_transformed = librosa.effects.time_stretch(y_shifted, rate=time_stretch)
    return y_transformed


def save_emotion_analysis_outputs(segment_rows, avg_arousal, avg_valence, output_dir, input_audio_path):
    """Save segment-level calculations and visualization plots."""
    output_dir = Path(output_dir)
    base_name = Path(input_audio_path).stem

    # Save segment-level calculations as CSV
    analysis_df = pd.DataFrame(segment_rows)
    csv_path = output_dir / f"emotion_segment_analysis_{base_name}.csv"
    analysis_df.to_csv(csv_path, index=False)

    # Save human-readable summary with explicit averaging calculation
    sum_arousal = float(analysis_df["arousal"].sum())
    sum_valence = float(analysis_df["valence"].sum())
    n_segments = int(len(analysis_df))
    txt_path = output_dir / f"emotion_calculations_{base_name}.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("EMOTION CALCULATION SUMMARY\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Input file: {input_audio_path}\n")
        f.write(f"Number of segments: {n_segments}\n\n")
        f.write("Arousal average computation:\n")
        f.write(f"  sum(arousal_i) = {sum_arousal:.6f}\n")
        f.write(f"  avg_arousal = sum(arousal_i) / N = {sum_arousal:.6f} / {n_segments} = {avg_arousal:.6f}\n\n")
        f.write("Valence average computation:\n")
        f.write(f"  sum(valence_i) = {sum_valence:.6f}\n")
        f.write(f"  avg_valence = sum(valence_i) / N = {sum_valence:.6f} / {n_segments} = {avg_valence:.6f}\n\n")
        f.write("Per-segment predictions:\n")
        f.write("segment,start_time_s,end_time_s,arousal,valence,emotion\n")
        for row in segment_rows:
            f.write(
                f"{row['segment']},{row['start_time_s']:.2f},{row['end_time_s']:.2f},"
                f"{row['arousal']:.6f},{row['valence']:.6f},{row['emotion']}\n"
            )

    # Plot 1: Segment-wise arousal and valence with overall means
    fig1_path = output_dir / f"emotion_timeseries_{base_name}.png"
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(13, 7))
    x = analysis_df["segment"].to_numpy()
    arousal_values = analysis_df["arousal"].to_numpy()
    valence_values = analysis_df["valence"].to_numpy()

    ax.plot(x, arousal_values, color="#e63946", linewidth=2.6, marker="o", markersize=6, label="Arousal")
    ax.plot(x, valence_values, color="#457b9d", linewidth=2.6, marker="s", markersize=6, label="Valence")

    ax.fill_between(x, arousal_values, avg_arousal, color="#e63946", alpha=0.10)
    ax.fill_between(x, valence_values, avg_valence, color="#457b9d", alpha=0.10)

    ax.axhline(avg_arousal, linestyle="--", linewidth=2, color="#d62828", label=f"Avg Arousal = {avg_arousal:.3f}")
    ax.axhline(avg_valence, linestyle="--", linewidth=2, color="#1d3557", label=f"Avg Valence = {avg_valence:.3f}")

    max_arousal_idx = int(np.argmax(arousal_values))
    max_valence_idx = int(np.argmax(valence_values))
    ax.scatter([x[max_arousal_idx]], [arousal_values[max_arousal_idx]], s=130, color="#d62828", edgecolor="white", linewidth=1.2, zorder=5)
    ax.scatter([x[max_valence_idx]], [valence_values[max_valence_idx]], s=130, color="#1d3557", edgecolor="white", linewidth=1.2, zorder=5)
    ax.annotate(
        f"Peak Arousal\nS{x[max_arousal_idx]}: {arousal_values[max_arousal_idx]:.2f}",
        xy=(x[max_arousal_idx], arousal_values[max_arousal_idx]),
        xytext=(10, 16),
        textcoords="offset points",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.8),
        arrowprops=dict(arrowstyle="->", alpha=0.6),
    )
    ax.annotate(
        f"Peak Valence\nS{x[max_valence_idx]}: {valence_values[max_valence_idx]:.2f}",
        xy=(x[max_valence_idx], valence_values[max_valence_idx]),
        xytext=(10, -30),
        textcoords="offset points",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.8),
        arrowprops=dict(arrowstyle="->", alpha=0.6),
    )

    ax.set_title("Segment-wise Emotion Predictions", fontsize=15, pad=12, weight="bold")
    ax.set_xlabel("Segment Number", fontsize=11)
    ax.set_ylabel("Predicted Value (0 to 1)", fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_xlim(1, max(1, n_segments))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(fig1_path, dpi=260)
    plt.close()

    # Plot 2: Arousal-Valence scatter with centroid and quadrants
    fig2_path = output_dir / f"arousal_valence_scatter_{base_name}.png"
    fig, ax = plt.subplots(figsize=(9, 9))

    ax.axvspan(0.5, 1.0, ymin=0.5, ymax=1.0, facecolor="#ffd6a5", alpha=0.25)  # Happy/Excited
    ax.axvspan(0.5, 1.0, ymin=0.0, ymax=0.5, facecolor="#ffadad", alpha=0.25)  # Angry/Frustrated
    ax.axvspan(0.0, 0.5, ymin=0.5, ymax=1.0, facecolor="#caffbf", alpha=0.25)  # Calm/Content
    ax.axvspan(0.0, 0.5, ymin=0.0, ymax=0.5, facecolor="#bde0fe", alpha=0.25)  # Sad/Depressed

    ax.scatter(
        analysis_df["arousal"],
        analysis_df["valence"],
        s=75,
        color="#2a9d8f",
        edgecolors="white",
        linewidth=0.9,
        alpha=0.9,
        label="Segments",
    )
    ax.plot(analysis_df["arousal"], analysis_df["valence"], color="#2a9d8f", alpha=0.35, linewidth=1.5)
    ax.scatter([avg_arousal], [avg_valence], marker="*", s=380, color="#e76f51", edgecolors="black", linewidth=1.0, label="Song Average")
    ax.axvline(0.5, linestyle="--", linewidth=1.5, color="#6c757d")
    ax.axhline(0.5, linestyle="--", linewidth=1.5, color="#6c757d")
    ax.text(0.74, 0.94, "Excited/Happy", ha="center", va="center", fontsize=10, weight="bold")
    ax.text(0.74, 0.06, "Angry/Frustrated", ha="center", va="center", fontsize=10, weight="bold")
    ax.text(0.26, 0.94, "Content/Calm", ha="center", va="center", fontsize=10, weight="bold")
    ax.text(0.26, 0.06, "Sad/Depressed", ha="center", va="center", fontsize=10, weight="bold")

    ax.annotate(
        f"Average\n({avg_arousal:.2f}, {avg_valence:.2f})",
        xy=(avg_arousal, avg_valence),
        xytext=(12, 12),
        textcoords="offset points",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.85),
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Arousal", fontsize=11)
    ax.set_ylabel("Valence", fontsize=11)
    ax.set_title("Arousal-Valence Space", fontsize=15, pad=12, weight="bold")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(fig2_path, dpi=260)
    plt.close()

    return csv_path, txt_path, fig1_path, fig2_path

def demo(audio_file, output_dir=None):
    """Run the complete emotion recognition and transformation pipeline"""
    
    if output_dir is None:
        output_dir = PROJECT_ROOT / "demo_output"
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Load audio file
    if not os.path.exists(audio_file):
        raise FileNotFoundError(f"Audio file not found: {audio_file}")
    
    print(f"\n{'='*60}")
    print("🎵 MUSICAL EMOTION RECOGNITION & TRANSFORMATION DEMO")
    print(f"{'='*60}\n")
    
    print(f"📂 Input audio: {audio_file}")
    y, sr = librosa.load(audio_file, sr=SR)
    duration = librosa.get_duration(y=y, sr=sr)
    print(f"⏱️  Duration: {duration:.2f}s | Sample Rate: {sr}Hz")
    
    # Load model
    model = load_model()
    
    # Process in segments and collect emotions
    num_segments = max(1, int(np.ceil(duration / SEGMENT_LENGTH)))
    print(f"\n📊 Processing {num_segments} segment(s)...\n")
    
    arousal_list = []
    valence_list = []
    segment_rows = []
    normal_segments = []
    opposite_segments = []
    
    for i in range(num_segments):
        start_time = i * SEGMENT_LENGTH
        end_time = min((i + 1) * SEGMENT_LENGTH, duration)
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        y_segment = y[start_sample:end_sample]
        
        # Extract and predict
        features = extract_features(y_segment, sr, N_MFCC, HOP_LENGTH)
        arousal, valence = predict_emotions(features, model)
        arousal_list.append(arousal)
        valence_list.append(valence)
        
        emotion_label = get_emotion_label(arousal, valence)
        print(f"Segment {i+1}/{num_segments} [{start_time:.1f}s-{end_time:.1f}s]")
        print(f"  Arousal: {arousal:.3f} (Energy level)")
        print(f"  Valence: {valence:.3f} (Positivity level)")
        print(f"  Emotion: {emotion_label}\n")

        segment_rows.append({
            "segment": i + 1,
            "start_time_s": float(start_time),
            "end_time_s": float(end_time),
            "arousal": float(arousal),
            "valence": float(valence),
            "emotion": emotion_label,
        })
        
        # Get transformations
        pitch_n, tempo_n = continuous_mapping(arousal, valence)
        pitch_o, tempo_o = opposite_mapping(arousal, valence)
        
        # Transform audio
        y_normal = transform_audio_segment(y_segment, sr, pitch_n, tempo_n)
        y_opposite = transform_audio_segment(y_segment, sr, pitch_o, tempo_o)
        
        normal_segments.append(y_normal)
        opposite_segments.append(y_opposite)
    
    # Concatenate all segments
    y_normal_full = np.concatenate(normal_segments)
    y_opposite_full = np.concatenate(opposite_segments)
    
    # Save outputs
    output_original = output_dir / "01_original.wav"
    output_normal = output_dir / "02_emotion_amplified.wav"
    output_opposite = output_dir / "03_emotion_inverted.wav"
    
    sf.write(output_original, y, sr)
    sf.write(output_normal, y_normal_full, sr)
    sf.write(output_opposite, y_opposite_full, sr)
    
    print(f"{'='*60}")
    print("✅ DEMO COMPLETE - FILES SAVED:")
    print(f"{'='*60}")
    print(f"📁 Output directory: {output_dir}\n")
    print(f"1️⃣  {output_original.name} - Original audio")
    print(f"2️⃣  {output_normal.name} - Emotion amplified (enhance detected feeling)")
    print(f"3️⃣  {output_opposite.name} - Emotion inverted (opposite feeling)\n")
    
    # Summary statistics
    avg_arousal = np.mean(arousal_list)
    avg_valence = np.mean(valence_list)
    overall_emotion = get_emotion_label(avg_arousal, avg_valence)

    csv_path, txt_path, fig1_path, fig2_path = save_emotion_analysis_outputs(
        segment_rows=segment_rows,
        avg_arousal=float(avg_arousal),
        avg_valence=float(avg_valence),
        output_dir=output_dir,
        input_audio_path=audio_file,
    )
    
    print(f"📈 OVERALL ANALYSIS:")
    print(f"   Average Arousal: {avg_arousal:.3f}")
    print(f"   Average Valence: {avg_valence:.3f}")
    print(f"   Overall Emotion: {overall_emotion}\n")

    print("📊 CALCULATION + GRAPH OUTPUTS:")
    print(f"   Segment CSV: {csv_path.name}")
    print(f"   Calculation summary: {txt_path.name}")
    print(f"   Segment time-series plot: {fig1_path.name}")
    print(f"   Arousal-valence scatter: {fig2_path.name}\n")
    
    print("Try playing all three files to hear the difference! 🎧\n")

if __name__ == "__main__":
    # Check if audio file is provided as argument
    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
    else:
        # Look for any audio file in the project
        audio_patterns = ["*.wav", "*.mp3", "*.m4a", "*.flac"]
        audio_files = []
        for pattern in audio_patterns:
            audio_files.extend(PROJECT_ROOT.glob(f"**/{pattern}"))
        
        if audio_files:
            audio_file = audio_files[0]
            print(f"Found audio file: {audio_file}")
        else:
            print("❌ No audio file found!")
            print("\nUsage: python demo.py <audio_file>")
            print("Example: python demo.py my_song.wav")
            sys.exit(1)
    
    try:
        demo(audio_file)
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
