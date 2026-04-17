"""
calibration.py
==============
Interactive calibration tool for user-specific EMG gesture recording.

Connects to Arduino, prompts user to perform each gesture, records EMG data,
and fine-tunes the pre-trained model on the user's specific electrode placement.

Usage:
  python calibration.py
  python calibration.py --port COM3 --duration 5 --gestures rest fist pinch
"""

import os
import sys
import json
import time
import argparse
import threading
import collections
import numpy as np
import serial
import serial.tools.list_ports
import torch
from torch.utils.data import DataLoader, TensorDataset

from gesture_model import (
    GestureClassifier, FeatureNormalizer, extract_features, NUM_FEATURES
)

# ============================================================================
#  Default Config
# ============================================================================
BAUD_RATE = 115200
SAMPLE_RATE_HZ = 150  # Arduino EMG sample rate from config.h
DEFAULT_GESTURES = ["rest", "fist", "pinch"]
DEFAULT_DURATION = 5  # seconds per gesture recording
DEFAULT_REPS = 3      # repetitions per gesture


def auto_detect_port():
    """Find Arduino serial port."""
    ports = serial.tools.list_ports.comports()
    if not ports:
        return None
    for port in ports:
        if "Arduino" in port.description or "CH340" in port.description:
            return port.device
    return ports[0].device


def record_emg(ser: serial.Serial, duration_sec: float):
    """
    Record 3-channel EMG from Arduino for a given duration.
    
    The Arduino sends CSV: Sig1,Env1,Sig2,Env2,Sig3,Env3
    We extract Sig1, Sig2, Sig3 (columns 0, 2, 4).
    
    Args:
        ser: Open serial port object
        duration_sec: How long to record in seconds
    
    Returns:
        2D numpy array of recorded EMG signal samples (shape: [N, 3])
    """
    ser.reset_input_buffer()
    
    # Flush initial garbage
    for _ in range(10):
        ser.readline()

    samples = []
    start_time = time.time()

    while (time.time() - start_time) < duration_sec:
        if ser.in_waiting:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) == 6:
                try:
                    sig1 = float(parts[0])
                    sig2 = float(parts[2])
                    sig3 = float(parts[4])
                    samples.append([sig1, sig2, sig3])
                except (ValueError, IndexError):
                    pass

    return np.array(samples, dtype=np.float32)


def run_calibration(port_name: str, gestures: list, duration: float,
                    reps: int, output_dir: str):
    """
    Run interactive calibration session.
    
    Args:
        port_name: Serial port
        gestures: List of gesture names to record
        duration: Seconds per recording
        reps: Number of repetitions per gesture
        output_dir: Where to save calibration data
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("    EMG Gesture Calibration Tool (3 Channels)")
    print("=" * 60)
    print(f"\nPort: {port_name}")
    print(f"Gestures to record: {gestures}")
    print(f"Duration per recording: {duration}s")
    print(f"Repetitions per gesture: {reps}")
    print(f"\nTotal recordings: {len(gestures) * reps}")
    print(f"Estimated time: {len(gestures) * reps * (duration + 3):.0f} seconds\n")

    input("Press ENTER when ready to begin...")

    all_data = {}  # gesture_name -> list of signal arrays
    
    print(f"Opening port {port_name}...")
    ser = serial.Serial(port_name, BAUD_RATE, timeout=1)
    print("Waiting for Arduino to reset...")
    time.sleep(2)  # Wait for Arduino bootloader to finish

    try:
        for gesture in gestures:
            all_data[gesture] = []
            print(f"\n--- Gesture: '{gesture}' ({reps} repetitions) ---")

            for rep in range(reps):
                print(f"\n  Rep {rep + 1}/{reps}")
                print(f"  Get ready to perform '{gesture}'...")
                
                # Countdown
                for i in range(3, 0, -1):
                    print(f"  {i}...")
                    time.sleep(1)
                
                print(f"  >>> GO! Perform '{gesture}' NOW! <<<")
                
                signal = record_emg(ser, duration)
                all_data[gesture].append(signal)
                
                print(f"  Done! Recorded {len(signal)} samples "
                      f"({len(signal)/SAMPLE_RATE_HZ:.1f}s)")
                
                if rep < reps - 1:
                    print("  Relax for a moment...")
                    time.sleep(2)
    finally:
        ser.close()

    # Save raw calibration data
    for gesture, signals in all_data.items():
        for i, sig in enumerate(signals):
            fname = os.path.join(output_dir, f"{gesture}_rep{i}.npy")
            np.save(fname, sig)
    
    print(f"\nRaw data saved to {output_dir}/")
    return all_data


def extract_calibration_features(all_data: dict, window_size: int = 30,
                                  step_size: int = 10):
    """
    Extract features from calibration recordings.
    
    Uses smaller windows (30 samples at 150Hz ≈ 200ms) matching the live
    inference window size.

    Args:
        all_data: dict of gesture_name -> list of signal arrays
        window_size: samples per window
        step_size: step between windows

    Returns:
        X: (N, NUM_FEATURES) feature array
        y: (N,) label array
        label_map: dict of gesture_name -> int
    """
    gesture_names = list(all_data.keys())
    label_map = {name: idx for idx, name in enumerate(gesture_names)}

    all_features = []
    all_labels = []

    for gesture, signals in all_data.items():
        label = label_map[gesture]
        for signal in signals:
            for start in range(0, len(signal) - window_size + 1, step_size):
                window = signal[start:start + window_size]
                feats = extract_features(window, sample_rate=150.0)
                all_features.append(feats)
                all_labels.append(label)

    if not all_features:
        print("WARNING: No features extracted! Was the recording duration too short?")
        return np.zeros((0, NUM_FEATURES), dtype=np.float32), np.zeros(0, dtype=np.int64), label_map

    X = np.array(all_features, dtype=np.float32)
    y = np.array(all_labels, dtype=np.int64)
    return X, y, label_map


def finetune_model(X: np.ndarray, y: np.ndarray, num_classes: int,
                   pretrained_path: str = None, output_dir: str = "models",
                   epochs: int = 100, lr: float = 0.0005):
    """
    Fine-tune (or train from scratch) on user's calibration data.
    """
    if len(X) == 0:
        print("ERROR: Cannot fine-tune model with 0 samples.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    normalizer = FeatureNormalizer()
    X_norm = normalizer.fit_transform(X)
    normalizer.save(os.path.join(output_dir, "feature_normalizer_user.npz"))

    model = GestureClassifier(num_features=NUM_FEATURES, num_classes=num_classes,
                               seq_mode=False).to(device)

    if pretrained_path and os.path.exists(pretrained_path):
        print(f"Loading pre-trained weights from {pretrained_path}")
        checkpoint = torch.load(pretrained_path, map_location=device,
                                weights_only=True)
        # Load what we can (class count might differ)
        state = checkpoint['model_state_dict']
        model_state = model.state_dict()
        compatible = {k: v for k, v in state.items()
                      if k in model_state and v.shape == model_state[k].shape}
        model_state.update(compatible)
        model.load_state_dict(model_state)
        print(f"  Loaded {len(compatible)}/{len(state)} layers")

    # DataLoader
    dataset = TensorDataset(
        torch.tensor(X_norm, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long)
    )
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

    best_acc = -1.0
    print(f"\nFine-tuning on {len(X)} samples, {num_classes} classes...")

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_X, batch_y in loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_y)
            _, predicted = torch.max(logits, 1)
            correct += (predicted == batch_y).sum().item()
            total += len(batch_y)

        scheduler.step()
        acc = correct / total if total > 0 else 0.0

        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | "
                  f"Loss: {total_loss/total if total > 0 else 0.0:.4f} | Acc: {acc:.3f}")

        if acc > best_acc:
            best_acc = acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'num_features': NUM_FEATURES,
                'num_classes': num_classes,
                'seq_mode': False,
                'best_acc': best_acc,
            }, os.path.join(output_dir, "gesture_classifier_user.pth"))

    print(f"\nFine-tuning complete! Best accuracy: {best_acc:.1%}")
    print(f"Model saved to {os.path.join(output_dir, 'gesture_classifier_user.pth')}")


def main():
    parser = argparse.ArgumentParser(description="EMG Gesture Calibration")
    parser.add_argument("--port", type=str, default=None,
                        help="Serial port (auto-detect if not specified)")
    parser.add_argument("--gestures", type=str, nargs="*", default=None,
                        help="Gesture names to calibrate (default: rest, fist, pinch)")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION,
                        help="Seconds per recording")
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS,
                        help="Repetitions per gesture")
    parser.add_argument("--pretrained", type=str, default="models/gesture_classifier.pth",
                        help="Path to pre-trained model (for fine-tuning)")
    parser.add_argument("--output_dir", type=str, default="models",
                        help="Output directory")
    parser.add_argument("--cal_data_dir", type=str, default="calibration_data",
                        help="Where to save raw calibration recordings")

    args = parser.parse_args()

    # Auto-detect port
    port = args.port or auto_detect_port()
    if not port:
        print("ERROR: No serial port found! Connect your Arduino.")
        sys.exit(1)

    gestures = args.gestures or DEFAULT_GESTURES

    # Record
    all_data = run_calibration(
        port, gestures, args.duration, args.reps, args.cal_data_dir
    )

    # Extract features
    X, y, label_map = extract_calibration_features(all_data)
    print(f"\nExtracted {len(X)} feature vectors from calibration data")
    print(f"Label map: {label_map}")

    # Save label map
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "user_gesture_classes.json"), "w") as f:
        json.dump({
            "label_map": label_map,
            "num_classes": len(label_map),
            "gesture_names": {str(v): k for k, v in label_map.items()},
        }, f, indent=2)

    # Fine-tune
    finetune_model(
        X, y,
        num_classes=len(label_map),
        pretrained_path=args.pretrained,
        output_dir=args.output_dir,
        epochs=100,
    )

    # Update gesture_config to use user model
    config_path = "gesture_config.json"
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = json.load(f)
        config["use_user_model"] = True
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
        print(f"\nUpdated {config_path}: use_user_model = true")

    print("\n" + "=" * 60)
    print("  Calibration complete!")
    print("  Run: python live_classifier.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
