"""
train_gesture_model.py
======================
Train the EMG gesture classifier on the 3DC dataset.

The 3DC dataset has 22 participants, 10 EMG channels, 11 gesture classes.
Since our hardware has only 1 channel (wrist bracelet), we:
  1. Find the best single channel via cross-validation
  2. Extract 22 time+frequency features per window
  3. Build temporal sequences of consecutive windows
  4. Train a 1D-CNN with residual blocks

Usage:
  python train_gesture_model.py
  python train_gesture_model.py --epochs 80 --best_channel 7
  python train_gesture_model.py --participants 1 2 3 --epochs 10  (quick test)
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from gesture_model import (
    GestureClassifier, FeatureNormalizer, NUM_FEATURES,
    extract_features, extract_features_multi_window, build_sequences
)

# ============================================================================
#  3DC Dataset Gesture Class Mapping
# ============================================================================
# Original 3DC classes (11):
#   0: No Motion, 1: Radial Deviation, 2: Wrist Flexion, 3: Ulnar Deviation,
#   4: Wrist Extension, 5: Supination, 6: Pronation, 7: Power Grip,
#   8: Open Hand, 9: Chuck Grip, 10: Pinch Grip

GESTURE_MAP = {
    0: 0,   # No Motion -> Rest
    2: 4,   # Wrist Flexion -> Wrist Flexion
    4: 5,   # Wrist Extension -> Wrist Extension
    7: 1,   # Power Grip -> Fist
    8: 2,   # Open Hand -> Open Hand
    9: 6,   # Chuck Grip -> Chuck Grip
    10: 3,  # Pinch Grip -> Pinch
}

GESTURE_NAMES = {
    0: "rest",
    1: "fist",
    2: "open_hand",
    3: "pinch",
    4: "wrist_flexion",
    5: "wrist_extension",
    6: "chuck_grip",
}


def load_3dc_dataset(dataset_path, participants=None, channel=None,
                     window_size=200, step_size=50):
    """
    Load the 3DC dataset and extract features.

    Returns:
        features: np.ndarray (N, 22)
        labels: np.ndarray (N,)
        channel_used: int
    """
    if participants is None:
        all_dirs = sorted(os.listdir(dataset_path))
        participants = []
        for d in all_dirs:
            if d.startswith("Participant"):
                try:
                    participants.append(int(d.replace("Participant", "")))
                except ValueError:
                    pass

    print(f"Loading 3DC dataset from {dataset_path}")
    print(f"Participants: {participants}")
    print(f"Window: {window_size} samples, Step: {step_size} samples")
    print(f"Features per window: {NUM_FEATURES}")

    if channel is not None:
        X, y = _load_single_channel(dataset_path, participants, channel,
                                     window_size, step_size)
        return X, y, channel
    else:
        print("Finding best single channel (testing channels 0-9)...")
        best_acc = 0
        best_ch = 0

        test_participants = participants[:min(5, len(participants))]

        for ch in range(10):
            X_ch, y_ch = _load_single_channel(dataset_path, test_participants,
                                               ch, window_size, step_size)
            if len(X_ch) < 100:
                continue

            from sklearn.ensemble import RandomForestClassifier
            from sklearn.preprocessing import StandardScaler

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_ch)

            X_tr, X_te, y_tr, y_te = train_test_split(
                X_scaled, y_ch, test_size=0.2, random_state=42, stratify=y_ch
            )

            clf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
            clf.fit(X_tr, y_tr)
            acc = clf.score(X_te, y_te)
            print(f"  Channel {ch}: accuracy = {acc:.3f} ({len(X_ch)} samples)")

            if acc > best_acc:
                best_acc = acc
                best_ch = ch

        print(f"  Best channel: {best_ch} (accuracy {best_acc:.3f})")

        X, y = _load_single_channel(dataset_path, participants, best_ch,
                                     window_size, step_size)
        return X, y, best_ch


def _load_single_channel(dataset_path, participants, channel,
                          window_size, step_size):
    """Load features from a single EMG channel across participants."""
    all_features = []
    all_labels = []

    for p_num in tqdm(participants, desc=f"Loading ch{channel}"):
        p_dir = os.path.join(dataset_path, f"Participant{p_num}")
        if not os.path.isdir(p_dir):
            continue

        for split in ["train", "test"]:
            emg_dir = os.path.join(p_dir, split, "EMG")
            if not os.path.isdir(emg_dir):
                continue

            for fname in sorted(os.listdir(emg_dir)):
                if not fname.endswith(".txt"):
                    continue

                parts = fname.replace(".txt", "").split("_")
                if len(parts) < 5:
                    continue

                try:
                    gesture_3dc = int(parts[-1])
                except ValueError:
                    continue

                if gesture_3dc not in GESTURE_MAP:
                    continue

                our_label = GESTURE_MAP[gesture_3dc]

                fpath = os.path.join(emg_dir, fname)
                try:
                    data = np.loadtxt(fpath, delimiter=",")
                except Exception:
                    continue

                if data.ndim < 2 or data.shape[1] <= channel:
                    continue

                signal = data[:, channel].astype(np.float32)

                # 3DC dataset is 1000 Hz
                feats = extract_features_multi_window(
                    signal, window_size, step_size, sample_rate=1000.0
                )

                if len(feats) > 0:
                    all_features.append(feats)
                    all_labels.append(
                        np.full(len(feats), our_label, dtype=np.int64)
                    )

    if not all_features:
        return np.zeros((0, NUM_FEATURES), dtype=np.float32), np.zeros(0, dtype=np.int64)

    X = np.concatenate(all_features, axis=0)
    y = np.concatenate(all_labels, axis=0)
    return X, y


def augment_features(X, y, noise_std=0.05, scale_range=(0.8, 1.2)):
    """Data augmentation: add Gaussian noise + random scaling."""
    N = len(X)
    # Noisy copies
    noise = np.random.randn(N, X.shape[1]).astype(np.float32) * noise_std
    X_noisy = X + noise

    # Scaled copies
    scales = np.random.uniform(scale_range[0], scale_range[1], size=(N, 1)).astype(np.float32)
    X_scaled = X * scales

    X_aug = np.concatenate([X, X_noisy, X_scaled], axis=0)
    y_aug = np.concatenate([y, y, y], axis=0)

    # Shuffle
    idx = np.random.permutation(len(X_aug))
    return X_aug[idx], y_aug[idx]


def train(X_train, y_train, X_val, y_val, num_classes=7,
          epochs=80, batch_size=256, lr=0.001, output_dir="models",
          use_sequences=True, seq_len=8):
    """Train the model with optional sequence mode."""
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nTraining device: {device}")

    if use_sequences:
        print(f"Building sequences (seq_len={seq_len})...")
        X_train_seq, y_train_seq = build_sequences(X_train, y_train, seq_len)
        X_val_seq, y_val_seq = build_sequences(X_val, y_val, seq_len)
        print(f"  Train sequences: {len(X_train_seq)}")
        print(f"  Val sequences:   {len(X_val_seq)}")

        if len(X_train_seq) == 0:
            print("Warning: No sequences built. Falling back to non-seq mode.")
            use_sequences = False

    if use_sequences:
        train_X = torch.tensor(X_train_seq, dtype=torch.float32)
        train_y = torch.tensor(y_train_seq, dtype=torch.long)
        val_X = torch.tensor(X_val_seq, dtype=torch.float32)
        val_y = torch.tensor(y_val_seq, dtype=torch.long)
        seq_mode = True
    else:
        train_X = torch.tensor(X_train, dtype=torch.float32)
        train_y = torch.tensor(y_train, dtype=torch.long)
        val_X = torch.tensor(X_val, dtype=torch.float32)
        val_y = torch.tensor(y_val, dtype=torch.long)
        seq_mode = False

    print(f"Train: {len(train_X)}, Val: {len(val_X)}")
    print(f"Mode: {'sequence Conv1D' if seq_mode else 'FC only'}")
    print(f"Class distribution: {np.bincount(train_y.numpy(), minlength=num_classes)}")

    train_dl = DataLoader(
        TensorDataset(train_X, train_y),
        batch_size=batch_size, shuffle=True, drop_last=True
    )
    val_dl = DataLoader(
        TensorDataset(val_X, val_y),
        batch_size=batch_size
    )

    model = GestureClassifier(
        num_features=NUM_FEATURES, num_classes=num_classes,
        seq_mode=seq_mode
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # Class weights
    class_counts = np.bincount(train_y.numpy(), minlength=num_classes).astype(np.float32)
    class_weights = 1.0 / (class_counts + 1e-6)
    class_weights = class_weights / class_weights.sum() * num_classes
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0
    patience = 25
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        for batch_X, batch_y in train_dl:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * len(batch_y)
            _, predicted = torch.max(logits, 1)
            train_correct += (predicted == batch_y).sum().item()
            train_total += len(batch_y)

        scheduler.step()

        # Validate
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch_X, batch_y in val_dl:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                logits = model(batch_X)
                loss = criterion(logits, batch_y)
                val_loss += loss.item() * len(batch_y)
                _, predicted = torch.max(logits, 1)
                val_correct += (predicted == batch_y).sum().item()
                val_total += len(batch_y)

        train_acc = train_correct / max(train_total, 1)
        val_acc = val_correct / max(val_total, 1)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{epochs} | "
                  f"Train Loss: {train_loss/max(train_total,1):.4f} "
                  f"Acc: {train_acc:.3f} | "
                  f"Val Loss: {val_loss/max(val_total,1):.4f} "
                  f"Acc: {val_acc:.3f} | "
                  f"LR: {scheduler.get_last_lr()[0]:.6f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'num_features': NUM_FEATURES,
                'num_classes': num_classes,
                'seq_mode': seq_mode,
                'best_val_acc': best_val_acc,
            }, os.path.join(output_dir, "gesture_classifier.pth"))
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    print(f"\nBest validation accuracy: {best_val_acc:.1%}")
    print(f"Model saved to {os.path.join(output_dir, 'gesture_classifier.pth')}")

    # Save class info
    with open(os.path.join(output_dir, "gesture_classes.json"), "w") as f:
        json.dump({
            "num_classes": num_classes,
            "gesture_names": {str(k): v for k, v in GESTURE_NAMES.items()},
            "3dc_mapping": {str(k): v for k, v in GESTURE_MAP.items()},
        }, f, indent=2)

    return model, best_val_acc


def main():
    parser = argparse.ArgumentParser(description="Train EMG Gesture Classifier")
    parser.add_argument("--dataset_path", type=str, default="3DCDataset-main")
    parser.add_argument("--participants", type=int, nargs="*", default=None)
    parser.add_argument("--best_channel", type=int, default=None,
                        help="Channel to use (0-9). None = auto-select.")
    parser.add_argument("--window_size", type=int, default=200,
                        help="Window size in samples (200 = 200ms at 1kHz)")
    parser.add_argument("--step_size", type=int, default=50)
    parser.add_argument("--seq_len", type=int, default=8,
                        help="Number of consecutive windows per sequence")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--no_sequences", action="store_true",
                        help="Disable sequence mode (use FC only)")
    parser.add_argument("--augment", action="store_true", default=True,
                        help="Enable data augmentation")
    parser.add_argument("--output_dir", type=str, default="models")

    args = parser.parse_args()

    # Load dataset
    X, y, channel_used = load_3dc_dataset(
        args.dataset_path,
        participants=args.participants,
        channel=args.best_channel,
        window_size=args.window_size,
        step_size=args.step_size,
    )
    print(f"\nUsing channel {channel_used}")
    print(f"Total feature vectors: {len(X)}, shape: {X.shape}")

    if len(X) == 0:
        print("ERROR: No data loaded!")
        sys.exit(1)

    # Normalize
    normalizer = FeatureNormalizer()
    X_norm = normalizer.fit_transform(X)

    os.makedirs(args.output_dir, exist_ok=True)
    normalizer.save(os.path.join(args.output_dir, "feature_normalizer.npz"))

    # Augment
    if args.augment:
        print("Augmenting data (3x)...")
        X_norm, y = augment_features(X_norm, y)
        print(f"  After augmentation: {len(X_norm)} samples")

    # Split (stratified)
    X_train, X_val, y_train, y_val = train_test_split(
        X_norm, y, test_size=0.15, random_state=42, stratify=y
    )

    # Save config
    with open(os.path.join(args.output_dir, "train_config.json"), "w") as f:
        json.dump({
            "channel_used": channel_used,
            "window_size": args.window_size,
            "step_size": args.step_size,
            "seq_len": args.seq_len,
            "num_features": NUM_FEATURES,
        }, f, indent=2)

    # Train
    model, best_acc = train(
        X_train, y_train, X_val, y_val,
        num_classes=len(GESTURE_NAMES),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        output_dir=args.output_dir,
        use_sequences=not args.no_sequences,
        seq_len=args.seq_len,
    )

    print(f"\nDone! Best accuracy: {best_acc:.1%}")
    print(f"Files in {args.output_dir}/:")
    for f in sorted(os.listdir(args.output_dir)):
        print(f"  {f}")


if __name__ == "__main__":
    main()
