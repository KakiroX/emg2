"""
train_unified.py
================
Unified training script for EMG gesture recognition.
Allows training on 3DC dataset, User Calibration data, or both.

Modes:
  - 3dc:      Train only on the 3DC dataset (base model).
  - user:     Train only on your recorded calibration data.
  - combined: Train on both datasets combined.
  - finetune: Train on 3DC first, then fine-tune on User data.

Usage:
  python train_unified.py --mode user
  python train_unified.py --mode 3dc --participants 1 2 3
  python train_unified.py --mode combined
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
from sklearn.model_selection import train_test_split

from gesture_model import (
    GestureClassifier, FeatureNormalizer, NUM_FEATURES, extract_features,
    extract_features_multi_window
)
import train_gesture_model
import calibration

# Shared constants
DEFAULT_GESTURES = ["pinch", "fist", "rest"]
NAME_TO_LABEL_FULL = {"pinch": 0, "fist": 1, "rest": 2}


def load_user_data(data_dir="calibration_data", gestures=None, window_size=30, step_size=10):
    """Load user calibration data from .npy files."""
    if not os.path.exists(data_dir):
        print(f"Warning: User data directory {data_dir} not found.")
        return None, None

    all_features = []
    all_labels = []

    if gestures is None:
        gestures = DEFAULT_GESTURES

    # Create mapping for selected gestures
    label_map = {name: idx for idx, name in enumerate(gestures)}

    files = [f for f in os.listdir(data_dir) if f.endswith(".npy")]
    
    for gesture_name in gestures:
        if gesture_name not in label_map: continue
        label = label_map[gesture_name]
        
        rep_files = [f for f in files if f.startswith(f"{gesture_name}_rep")]
        if not rep_files:
            print(f"Warning: No data found for gesture '{gesture_name}'")
            continue

        for rf in rep_files:
            signal = np.load(os.path.join(data_dir, rf))
            feats = extract_features_multi_window(
                signal, window_size=window_size, step_size=step_size, sample_rate=100.0
            )
            if len(feats) > 0:
                all_features.append(feats)
                all_labels.append(np.full(len(feats), label, dtype=np.int64))

    if not all_features:
        return None, None

    X = np.concatenate(all_features, axis=0)
    y = np.concatenate(all_labels, axis=0)
    return X, y


def filter_3dc_data(X, y, selected_gestures):
    """Filter 3DC data to only include selected gestures and remap labels."""
    # 3DC mapping: 0: pinch, 1: fist, 2: rest
    # Create mapping from 3DC labels to our new labels
    remap = {}
    for idx, name in enumerate(selected_gestures):
        if name in NAME_TO_LABEL_FULL:
            old_label = NAME_TO_LABEL_FULL[name]
            remap[old_label] = idx
    
    mask = np.isin(y, list(remap.keys()))
    X_filtered = X[mask]
    y_filtered = np.array([remap[label] for label in y[mask]], dtype=np.int64)
    
    return X_filtered, y_filtered


def main():
    parser = argparse.ArgumentParser(description="Unified EMG Training")
    parser.add_argument("--mode", type=str, choices=["3dc", "user", "combined", "finetune"],
                        default="user", help="Training mode")
    parser.add_argument("--gestures", type=str, nargs="*", default=DEFAULT_GESTURES,
                        help="Gestures to include (subset of pinch, fist, rest)")
    parser.add_argument("--participants", type=int, nargs="*", default=None,
                        help="Participants for 3DC mode (default: all)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--output_dir", type=str, default="models")
    parser.add_argument("--no_seq", action="store_true", help="Disable sequence mode")

    args = parser.parse_args()

    num_classes = len(args.gestures)
    if num_classes < 2:
        print("Error: Select at least 2 gestures for classification.")
        sys.exit(1)

    X_3dc, y_3dc = None, None
    X_user, y_user = None, None

    # 1. Load Data
    if args.mode in ["3dc", "combined", "finetune"]:
        print(f"\n--- Loading 3DC Dataset (Gestures: {args.gestures}) ---")
        try:
            X_3dc_raw, y_3dc_raw, _ = train_gesture_model.load_3dc_dataset(
                "3DCDataset-main", participants=args.participants, channel=0
            )
            X_3dc, y_3dc = filter_3dc_data(X_3dc_raw, y_3dc_raw, args.gestures)
            print(f"  Loaded {len(X_3dc)} samples from 3DC.")
        except Exception as e:
            print(f"Error loading 3DC dataset: {e}")
            if args.mode == "3dc": sys.exit(1)

    if args.mode in ["user", "combined", "finetune"]:
        print(f"\n--- Loading User Calibration Data (Gestures: {args.gestures}) ---")
        X_user, y_user = load_user_data(gestures=args.gestures)
        if X_user is None:
            print("Error: No user data found for selected gestures! Run calibration.py first.")
            if args.mode == "user": sys.exit(1)
        print(f"  Loaded {len(X_user)} samples from User data.")

    # 2. Prepare Training Sets
    X_train, y_train = None, None
    model_name = "gesture_classifier.pth"
    norm_name = "feature_normalizer.npz"
    
    if args.mode == "3dc":
        X_train, y_train = X_3dc, y_3dc
        epochs = args.epochs or 60
    
    elif args.mode == "user":
        X_train, y_train = X_user, y_user
        epochs = args.epochs or 100
        model_name = "gesture_classifier_user.pth"
        norm_name = "feature_normalizer_user.npz"
        print("Augmenting user data...")
        X_train, y_train = train_gesture_model.augment_features(X_train, y_train)

    elif args.mode == "combined":
        X_train = np.concatenate([X_3dc, X_user], axis=0)
        y_train = np.concatenate([y_3dc, y_user], axis=0)
        epochs = args.epochs or 80
        model_name = "gesture_classifier_combined.pth"
        norm_name = "feature_normalizer_combined.npz"
    
    elif args.mode == "finetune":
        pass # Handled below

    # 3. Normalize & Train
    normalizer = FeatureNormalizer()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.mode == "finetune":
        print("\n=== Stage 1: Training on 3DC base data ===")
        X_3dc_norm = normalizer.fit_transform(X_3dc)
        X_t, X_v, y_t, y_v = train_test_split(X_3dc_norm, y_3dc, test_size=0.15, stratify=y_3dc)
        
        train_gesture_model.train(
            X_t, y_t, X_v, y_v, num_classes=num_classes, epochs=40,
            use_sequences=not args.no_seq, output_dir=args.output_dir
        )
        
        print("\n=== Stage 2: Fine-tuning on User data ===")
        # Fine-tune uses calibration.py logic but we need to ensure labels match
        calibration.finetune_model(
            X_user, y_user, num_classes=num_classes,
            pretrained_path=os.path.join(args.output_dir, "gesture_classifier.pth"),
            output_dir=args.output_dir,
            epochs=args.epochs or 60,
            lr=0.0002
        )
        # Final cleanup
        user_model = os.path.join(args.output_dir, "gesture_classifier_user.pth")
        final_model = os.path.join(args.output_dir, "gesture_classifier_finetuned.pth")
        if os.path.exists(user_model):
            if os.path.exists(final_model): os.remove(final_model)
            os.rename(user_model, final_model)
        
        normalizer.save(os.path.join(args.output_dir, "feature_normalizer_finetuned.npz"))
        print(f"\nFinetuned model saved to {final_model}")
        return

    # Standard training
    X_norm = normalizer.fit_transform(X_train)
    normalizer.save(os.path.join(args.output_dir, norm_name))

    X_t, X_v, y_t, y_v = train_test_split(
        X_norm, y_train, test_size=0.15, stratify=y_train
    )

    print(f"\nTraining model: {model_name} ({num_classes} classes)")
    model, _ = train_gesture_model.train(
        X_t, y_t, X_v, y_v,
        num_classes=num_classes,
        epochs=epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        output_dir=args.output_dir,
        use_sequences=not args.no_seq
    )

    # Rename
    default_path = os.path.join(args.output_dir, "gesture_classifier.pth")
    target_path = os.path.join(args.output_dir, model_name)
    if os.path.exists(default_path) and default_path != target_path:
        if os.path.exists(target_path): os.remove(target_path)
        os.rename(default_path, target_path)

    # Save class info
    with open(os.path.join(args.output_dir, model_name.replace(".pth", "_classes.json")), "w") as f:
        json.dump({
            "num_classes": num_classes,
            "gesture_names": {str(i): name for i, name in enumerate(args.gestures)},
        }, f, indent=2)

    print(f"\nDone! Model saved: {target_path}")


if __name__ == "__main__":
    main()
