import sys
import os
import json
import time
import threading
import collections
import serial
import serial.tools.list_ports
import numpy as np
import pyqtgraph as pg
import torch
from PyQt6.QtWidgets import QApplication, QMessageBox, QLabel, QVBoxLayout, QWidget
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont

# Import model components
from gesture_model import GestureClassifier, FeatureNormalizer, extract_features

# --- Configuration ---
BAUD_RATE = 115200
WINDOW_SIZE = 500  # Number of samples to show on screen (~3.3 seconds at 150Hz)
NUM_CHANNELS = 3

# Data buffers (thread-safe-ish via GIL and deque atomic appends)
data_buffers = {
    'sig1': collections.deque(np.zeros(WINDOW_SIZE), maxlen=WINDOW_SIZE),
    'env1': collections.deque(np.zeros(WINDOW_SIZE), maxlen=WINDOW_SIZE),
    'sig2': collections.deque(np.zeros(WINDOW_SIZE), maxlen=WINDOW_SIZE),
    'env2': collections.deque(np.zeros(WINDOW_SIZE), maxlen=WINDOW_SIZE),
    'sig3': collections.deque(np.zeros(WINDOW_SIZE), maxlen=WINDOW_SIZE),
    'env3': collections.deque(np.zeros(WINDOW_SIZE), maxlen=WINDOW_SIZE),
}

def load_classification_assets():
    """Load model, normalizer and class names based on gesture_config.json."""
    config_path = "gesture_config.json"
    if not os.path.exists(config_path):
        return None, None, {}, {}

    with open(config_path, "r") as f:
        config = json.load(f)

    if config.get("use_user_model", False):
        model_path = config.get("user_model_path", "models/gesture_classifier_user.pth")
        norm_path = config.get("user_normalizer_path", "models/feature_normalizer_user.npz")
        classes_path = "models/user_gesture_classes.json"
    else:
        model_path = config.get("model_path", "models/gesture_classifier.pth")
        norm_path = config.get("normalizer_path", "models/feature_normalizer.npz")
        classes_path = "models/gesture_classes.json"

    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return None, None, {}, config

    # Load model
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = GestureClassifier(
        num_features=checkpoint.get('num_features', 66),
        num_classes=checkpoint['num_classes'],
        seq_mode=checkpoint.get('seq_mode', False),
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Load normalizer
    normalizer = FeatureNormalizer()
    if os.path.exists(norm_path):
        normalizer.load(norm_path)

    # Load class names
    gesture_names = {}
    if os.path.exists(classes_path):
        with open(classes_path, "r") as f:
            classes_info = json.load(f)
        if "gesture_names" in classes_info:
            gesture_names = {int(k): v for k, v in classes_info["gesture_names"].items()}
        elif "label_map" in classes_info:
            gesture_names = {v: k for k, v in classes_info["label_map"].items()}

    return model, normalizer, gesture_names, config

def auto_detect_serial_port():
    """Finds the first available serial port, preferring Arduino UNO."""
    ports = serial.tools.list_ports.comports()
    if not ports:
        return None
    for port in ports:
        if "Arduino" in port.description or "CH340" in port.description or "ttyACM" in port.device:
            return port.device
    return ports[0].device # Fallback to first available

def serial_reader_thread(port_name):
    """Background thread to read from serial port continuously."""
    try:
        ser = serial.Serial(port_name, BAUD_RATE, timeout=1)
        print(f"Connected to {port_name} at {BAUD_RATE} baud.")
        
        # Flush initial garbage
        ser.reset_input_buffer()
        for _ in range(5): 
            ser.readline() 

        line_count = 0
        while True:
            if ser.in_waiting:
                raw_line = ser.readline()
                line = raw_line.decode('utf-8', errors='ignore').strip()
                if not line:
                    continue
                
                parts = line.split(',')
                if len(parts) == 6:
                    try:
                        # Emg Standalone format: Sig1,Env1,Sig2,Env2,Sig3,Env3
                        data_buffers['sig1'].append(float(parts[0]))
                        data_buffers['env1'].append(float(parts[1]))
                        data_buffers['sig2'].append(float(parts[2]))
                        data_buffers['env2'].append(float(parts[3]))
                        data_buffers['sig3'].append(float(parts[4]))
                        data_buffers['env3'].append(float(parts[5]))
                        
                        line_count += 1
                        if line_count % 100 == 0:
                            print(f"Received {line_count} packets... (Last: {line})")
                    except ValueError:
                        print(f"Skipping malformed line (ValueError): {line}")
                else:
                    if line_count < 10: # Only print first few malformed lines to avoid spam
                        print(f"Skipping malformed line (Unexpected length {len(parts)}): {line}")
    except Exception as e:
        print(f"Serial Error: {e}")

# --- GUI Setup ---
app = QApplication(sys.argv)

port = auto_detect_serial_port()
if not port:
    QMessageBox.critical(None, "Error", "No Serial Ports found! Please connect your Arduino UNO.")
    sys.exit(1)

# Load classifier assets
model, normalizer, gesture_names, config = load_classification_assets()
class_window_size = config.get("window_size_samples", 30)

# Start background thread for reading serial data
thread = threading.Thread(target=serial_reader_thread, args=(port,), daemon=True)
thread.start()

# Main Window
main_widget = QWidget()
main_widget.setWindowTitle("Real-Time EMG Signals & Gesture Indicator")
main_widget.resize(1000, 900)
main_widget.setStyleSheet("background-color: #121212;")
layout = QVBoxLayout()
main_widget.setLayout(layout)

# Indicator Labels
indicator_layout = QVBoxLayout()
gesture_label = QLabel("INITIALIZING...")
gesture_label.setFont(QFont("Consolas", 36, QFont.Weight.Bold))
gesture_label.setStyleSheet("color: #00E5FF; margin-top: 10px;")
gesture_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
indicator_layout.addWidget(gesture_label)

conf_label = QLabel("Confidence: 0%")
conf_label.setFont(QFont("Consolas", 16))
conf_label.setStyleSheet("color: #69F0AE; margin-bottom: 10px;")
conf_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
indicator_layout.addWidget(conf_label)
layout.addLayout(indicator_layout)

# Setup PyQtGraph Window
pg.setConfigOptions(antialias=True)
win = pg.GraphicsLayoutWidget()
win.setBackground('#121212')
layout.addWidget(win)

plots = []
curves_sig = []
curves_env = []

colors_sig = ['#00E5FF', '#69F0AE', '#FF4081'] # Cyan, Mint, Pink for raw signals
colors_env = ['#FFD740', '#FFAB40', '#E040FB'] # Yellow, Orange, Purple for envelopes

for i in range(NUM_CHANNELS):
    p = win.addPlot(title=f"EMG Channel {i+1}")
    p.showGrid(x=True, y=True, alpha=0.3)
    p.setLabel('left', 'Amplitude')
    p.setLabel('bottom', 'Samples')
    p.setYRange(0, 1024) # 10-bit ADC range
    
    # Add Legend
    p.addLegend(offset=(10, 10))
    
    # Raw Signal Curve (Thin line)
    curve_sig = p.plot(pen=pg.mkPen(colors_sig[i], width=1.5), name=f'Raw CH{i+1}')
    
    # Envelope Curve (Thick line, slightly glowing)
    curve_env = p.plot(pen=pg.mkPen(colors_env[i], width=3.5), name=f'Envelope CH{i+1}')
    
    plots.append(p)
    curves_sig.append(curve_sig)
    curves_env.append(curve_env)
    
    if i < NUM_CHANNELS - 1:
        win.nextRow()

# --- Update Function ---
def update():
    """Timer callback to update the plots and run classification."""
    # Convert deques to arrays
    sig1_arr = np.array(data_buffers['sig1'])
    sig2_arr = np.array(data_buffers['sig2'])
    sig3_arr = np.array(data_buffers['sig3'])
    
    env1_arr = np.array(data_buffers['env1'])
    env2_arr = np.array(data_buffers['env2'])
    env3_arr = np.array(data_buffers['env3'])

    # Update Plots
    curves_sig[0].setData(sig1_arr)
    curves_env[0].setData(env1_arr)
    curves_sig[1].setData(sig2_arr)
    curves_env[1].setData(env2_arr)
    curves_sig[2].setData(sig3_arr)
    curves_env[2].setData(env3_arr)

    # --- Classification ---
    if model is not None and len(sig1_arr) >= class_window_size:
        # Extract the last window_size samples for 3 channels
        # Shape: (class_window_size, 3)
        window = np.stack([
            sig1_arr[-class_window_size:],
            sig2_arr[-class_window_size:],
            sig3_arr[-class_window_size:]
        ], axis=1)
        
        # Extract features (66 features total)
        features = extract_features(window, sample_rate=150.0)
        
        # Normalize
        if normalizer and normalizer.mean is not None:
            features = normalizer.transform(features.reshape(1, -1))[0]
            
        # Inference
        with torch.no_grad():
            x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
            logits = model(x)
            probs = torch.softmax(logits, dim=-1)
            confidence, predicted = torch.max(probs, dim=-1)
            
        gesture_idx = predicted.item()
        conf = confidence.item()
        gesture_name = gesture_names.get(gesture_idx, f"CLASS {gesture_idx}")
        
        # Update labels
        gesture_label.setText(gesture_name.upper().replace('_', ' '))
        conf_label.setText(f"Confidence: {conf:.1%}")
        
        # Visual feedback for confidence
        if conf < config.get("confidence_threshold", 0.65):
            gesture_label.setStyleSheet("color: #555555; margin-top: 10px;") # Dim if uncertain
        else:
            # Color code based on gesture
            if "rest" in gesture_name.lower():
                gesture_label.setStyleSheet("color: #888888; margin-top: 10px;")
            elif "fist" in gesture_name.lower():
                gesture_label.setStyleSheet("color: #00E5FF; margin-top: 10px;")
            elif "pinch" in gesture_name.lower():
                gesture_label.setStyleSheet("color: #FF4081; margin-top: 10px;")
            else:
                gesture_label.setStyleSheet("color: #69F0AE; margin-top: 10px;")
    else:
        if model is None:
            gesture_label.setText("NO MODEL LOADED")
            gesture_label.setStyleSheet("color: #F44336; margin-top: 10px;")

# Setup Timer to update GUI at ~30 FPS
timer = QTimer()
timer.timeout.connect(update)
timer.start(30)

if __name__ == '__main__':
    print(f"Starting GUI with Gesture Indicator. Listening on {port}...")
    main_widget.show()
    sys.exit(app.exec())
