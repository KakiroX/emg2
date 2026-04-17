"""
gesture_model.py
================
1D-CNN classifier for EMG gesture recognition.
Designed for single-channel wrist-bracelet EMG from BioAmp EXG Pill + Arduino UNO.

Features extracted per window (18 total):
  Time-domain:  RMS, MAV, WL, ZC, SSC, Hjorth (Activity, Mobility, Complexity),
                Kurtosis, Skewness, Log Detector, IEMG
  Frequency:    Mean Freq, Median Freq, Spectral Entropy,
                Band Power (5 bands: 20-45, 45-100, 100-200, 200-300, 300-450 Hz)
                AR coefficients (2)
"""

import numpy as np
import torch
import torch.nn as nn

NUM_CHANNELS = 3
NUM_FEATURES_PER_CHANNEL = 22
NUM_FEATURES = NUM_CHANNELS * NUM_FEATURES_PER_CHANNEL  # 66 features per window


# =============================================================================
#  Feature Extraction (used by both training and live inference)
# =============================================================================

def extract_features(window: np.ndarray, sample_rate: float = 1000.0) -> np.ndarray:
    """
    Extract time + frequency domain features from a 2D EMG signal window.

    Args:
        window: 2D numpy array of EMG samples (shape: [window_size, NUM_CHANNELS]).
        sample_rate: Sampling rate in Hz (1000 for 3DC dataset, 150 for Arduino).

    Returns:
        1D numpy array of extracted features (66 features).
    """
    n = len(window)
    if n < 4:
        return np.zeros(NUM_FEATURES, dtype=np.float32)

    # If 1D was passed by mistake, make it 2D
    if window.ndim == 1:
        window = window.reshape(-1, 1)
        
    num_channels = min(window.shape[1], NUM_CHANNELS)
    all_features = []

    for c in range(num_channels):
        channel_data = window[:, c].astype(np.float64)

        # ---- Time-domain features ----
        abs_window = np.abs(channel_data)

        # 1. RMS
        rms = np.sqrt(np.mean(channel_data ** 2))
        # 2. MAV
        mav = np.mean(abs_window)
        # 3. IEMG (integrated EMG = sum of abs)
        iemg = np.sum(abs_window)
        # 4. Waveform Length
        diffs = np.diff(channel_data)
        wl = np.sum(np.abs(diffs))
        # 5. Zero Crossings
        signs = np.sign(channel_data)
        zc = float(np.sum(np.abs(np.diff(signs)) > 1))
        # 6. Slope Sign Changes
        ssc = float(np.sum(np.abs(np.diff(np.sign(diffs))) > 1)) if len(diffs) > 1 else 0.0
        # 7. Log Detector
        log_det = np.exp(np.mean(np.log(abs_window + 1e-10)))

        # Hjorth parameters
        var0 = np.var(channel_data)
        d1 = np.diff(channel_data)
        var1 = np.var(d1) if n > 1 else 0.0
        d2 = np.diff(d1) if len(d1) > 1 else np.array([0.0])
        var2 = np.var(d2)

        # 8. Activity
        activity = var0
        # 9. Mobility
        mobility = np.sqrt(var1 / var0) if var0 > 1e-12 else 0.0
        # 10. Complexity
        mob_d1 = np.sqrt(var2 / var1) if var1 > 1e-12 else 0.0
        complexity = mob_d1 / mobility if mobility > 1e-12 else 0.0

        # 11. Kurtosis
        mean_val = np.mean(channel_data)
        centered = channel_data - mean_val
        m4 = np.mean(centered ** 4)
        m2 = np.mean(centered ** 2)
        kurtosis = m4 / (m2 ** 2 + 1e-12) - 3.0

        # 12. Skewness
        m3 = np.mean(centered ** 3)
        skewness = m3 / (m2 ** 1.5 + 1e-12)

        # ---- Frequency-domain features ----
        # Power spectrum via FFT
        fft_vals = np.fft.rfft(channel_data)
        psd = np.abs(fft_vals) ** 2 / n
        freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)

        total_power = np.sum(psd) + 1e-12

        # 13. Mean Frequency
        mean_freq = np.sum(freqs * psd) / total_power

        # 14. Median Frequency
        cum_power = np.cumsum(psd)
        idx = min(np.searchsorted(cum_power, total_power / 2.0), len(freqs) - 1)
        median_freq = freqs[idx]

        # 15. Spectral Entropy
        psd_norm = psd / total_power
        psd_norm = psd_norm[psd_norm > 0]
        spectral_entropy = -np.sum(psd_norm * np.log2(psd_norm))

        # Band power (5 bands)
        # 16. 20-45 Hz
        bp1 = np.sum(psd[(freqs >= 20) & (freqs < 45)])
        # 17. 45-100 Hz
        bp2 = np.sum(psd[(freqs >= 45) & (freqs < 100)])
        # 18. 100-200 Hz
        bp3 = np.sum(psd[(freqs >= 100) & (freqs < 200)])
        # 19. 200-300 Hz
        bp4 = np.sum(psd[(freqs >= 200) & (freqs < 300)])
        # 20. 300-450 Hz
        bp5 = np.sum(psd[(freqs >= 300) & (freqs <= 450)])

        # Auto-regressive (AR) coefficients (order 2, Yule-Walker)
        # 21, 22. AR1, AR2
        ar = _simple_ar_coeffs(channel_data, order=2)

        features = [
            rms, mav, iemg, wl, zc, ssc, log_det,
            activity, mobility, complexity, kurtosis, skewness,
            mean_freq, median_freq, spectral_entropy,
            bp1, bp2, bp3, bp4, bp5,
            ar[0], ar[1]
        ]
        all_features.extend(features)

    # Pad with zeros if we provided fewer than NUM_CHANNELS channels
    if num_channels < NUM_CHANNELS:
        missing = NUM_CHANNELS - num_channels
        all_features.extend([0.0] * (missing * NUM_FEATURES_PER_CHANNEL))

    return np.array(all_features, dtype=np.float32)


def _simple_ar_coeffs(signal: np.ndarray, order: int = 2) -> tuple:
    """Compute AR coefficients using autocorrelation method (Yule-Walker)."""
    n = len(signal)
    if n < order + 1:
        return tuple([0.0] * order)

    # Autocorrelation
    sig = signal - np.mean(signal)
    r = np.correlate(sig, sig, mode='full')
    r = r[n - 1:]  # Positive lags only

    if r[0] < 1e-12:
        return tuple([0.0] * order)

    r = r / r[0]  # Normalize

    # Solve Yule-Walker equations for order 2
    if order == 2 and len(r) > 2:
        denom = 1 - r[1] ** 2
        if abs(denom) < 1e-12:
            return (0.0, 0.0)
        a1 = (r[1] - r[1] * r[2]) / denom  # Simplified
        a2 = (r[2] - r[1] ** 2) / denom
        return (float(a1), float(a2))

    return tuple([0.0] * order)


def extract_features_multi_window(signal: np.ndarray, window_size: int = 200,
                                   step_size: int = 50,
                                   sample_rate: float = 1000.0) -> np.ndarray:
    """
    Extract features from multiple sliding windows over a signal.

    Args:
        signal: 1D numpy array of EMG samples.
        window_size: Number of samples per window.
        step_size: Step between consecutive windows.
        sample_rate: Sampling rate in Hz.

    Returns:
        2D array of shape (num_windows, NUM_FEATURES).
    """
    features_list = []
    for start in range(0, len(signal) - window_size + 1, step_size):
        window = signal[start:start + window_size]
        features_list.append(extract_features(window, sample_rate))

    if not features_list:
        return np.zeros((0, NUM_FEATURES), dtype=np.float32)

    return np.array(features_list, dtype=np.float32)


def build_sequences(features: np.ndarray, labels: np.ndarray,
                    seq_len: int = 8) -> tuple:
    """
    Build sequences of consecutive feature vectors for Conv1D input.

    Args:
        features: (N, NUM_FEATURES)
        labels: (N,)
        seq_len: Number of consecutive windows per sequence

    Returns:
        X_seq: (M, NUM_FEATURES, seq_len) — ready for Conv1D
        y_seq: (M,)
    """
    N = len(features)
    if N < seq_len:
        return np.zeros((0, features.shape[1], seq_len)), np.zeros(0, dtype=np.int64)

    seqs = []
    labs = []
    for i in range(N - seq_len + 1):
        chunk_labels = labels[i:i + seq_len]
        # Only keep sequences where all windows have the same label
        if np.all(chunk_labels == chunk_labels[0]):
            seq = features[i:i + seq_len].T  # (NUM_FEATURES, seq_len)
            seqs.append(seq)
            labs.append(chunk_labels[0])

    if not seqs:
        return np.zeros((0, features.shape[1], seq_len)), np.zeros(0, dtype=np.int64)

    return np.array(seqs, dtype=np.float32), np.array(labs, dtype=np.int64)


# =============================================================================
#  1D-CNN Model with Residual Blocks
# =============================================================================

class ResBlock1D(nn.Module):
    """Residual block for 1D convolutions."""
    def __init__(self, channels, kernel_size=3, dropout=0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(channels),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.block(x))


class GestureClassifier(nn.Module):
    """
    1D-CNN with residual blocks for EMG gesture classification.

    Two modes:
      - seq_mode=True:  input [batch, NUM_FEATURES, seq_len] — Conv1D over time
      - seq_mode=False: input [batch, NUM_FEATURES] — FC only (for single vector)
    """

    def __init__(self, num_features: int = NUM_FEATURES, num_classes: int = 7,
                 seq_mode: bool = True):
        super().__init__()
        self.num_features = num_features
        self.num_classes = num_classes
        self.seq_mode = seq_mode

        if seq_mode:
            self.input_proj = nn.Sequential(
                nn.Conv1d(num_features, 128, kernel_size=1),
                nn.BatchNorm1d(128),
                nn.ReLU(),
            )
            self.res_blocks = nn.Sequential(
                ResBlock1D(128, kernel_size=3, dropout=0.2),
                ResBlock1D(128, kernel_size=3, dropout=0.2),
                ResBlock1D(128, kernel_size=3, dropout=0.2),
            )
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.classifier = nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Linear(64, num_classes),
            )
        else:
            self.classifier = nn.Sequential(
                nn.Linear(num_features, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, num_classes),
            )

    def forward(self, x):
        if self.seq_mode:
            x = self.input_proj(x)
            x = self.res_blocks(x)
            x = self.pool(x).squeeze(-1)
        return self.classifier(x)

    def predict(self, x):
        """Run inference and return class index + confidence."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=-1)
            confidence, predicted = torch.max(probs, dim=-1)
        return predicted, confidence


# =============================================================================
#  Feature Normalizer
# =============================================================================

class FeatureNormalizer:
    """Z-score normalizer that can be saved/loaded with the model."""

    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, features: np.ndarray):
        """Compute mean and std from training features. Shape: [N, num_features]."""
        self.mean = features.mean(axis=0)
        self.std = features.std(axis=0)
        self.std[self.std < 1e-8] = 1.0

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Normalize features using stored mean/std."""
        if self.mean is None:
            raise ValueError("Normalizer not fitted. Call fit() first.")
        return (features - self.mean) / self.std

    def fit_transform(self, features: np.ndarray) -> np.ndarray:
        self.fit(features)
        return self.transform(features)

    def save(self, path: str):
        np.savez(path, mean=self.mean, std=self.std)

    def load(self, path: str):
        data = np.load(path)
        self.mean = data['mean']
        self.std = data['std']
