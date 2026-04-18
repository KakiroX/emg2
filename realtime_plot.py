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
NUM_CHANNELS = 2
SAMPLE_RATE_HZ = 150.0

# Data buffers (thread-safe-ish via GIL and deque atomic appends)
data_buffers = {}
for i in range(NUM_CHANNELS):
    data_buffers[f'sig{i+1}'] = collections.deque(np.zeros(WINDOW_SIZE), maxlen=WINDOW_SIZE)
    data_buffers[f'env{i+1}'] = collections.deque(np.zeros(WINDOW_SIZE), maxlen=WINDOW_SIZE)

# Shared state for classification (updated by background thread)
classification_result = {
    'gesture_name': 'INITIALIZING...',
    'confidence': 0.0,
    'last_update': 0
}

# --- Serial Port Management ---
available_ports = []
active_port_index = 0
last_valid_time = time.time()
switch_requested = False

def get_all_ports():
    return [p.device for p in serial.tools.list_ports.comports()]

def switch_port(manual=False):
    """Signal the background thread to switch to the next available COM port."""
    global switch_requested
    switch_requested = True
    
    if manual:
        print("Manually switching port...")
    else:
        print("Auto-switching port (No data timeout)...")

def serial_reader_thread():
    """Background thread to read from serial port and run classification."""
    global available_ports, active_port_index, last_valid_time, switch_requested, classification_result
    
    # Initialize port list
    available_ports = get_all_ports()
    if available_ports:
        # Try to find Arduino-like description first
        for i, p in enumerate(serial.tools.list_ports.comports()):
            if "Arduino" in p.description or "CH340" in p.description or "ttyACM" in p.device:
                active_port_index = i
                break
    
    # Classification assets
    model, normalizer, gesture_names, config = load_classification_assets()
    class_window_size = config.get("window_size_samples", 30)
    classify_every_n = 5  # Only run model every N samples to save CPU
    sample_count = 0
    
    while True:
        # Handle port switching logic
        if switch_requested:
            switch_requested = False
            ports = get_all_ports()
            if ports:
                available_ports = ports
                active_port_index = (active_port_index + 1) % len(available_ports)
                print(f"Switching to port: {available_ports[active_port_index]}")
            last_valid_time = time.time() + 2.0
            
        if not available_ports:
            available_ports = get_all_ports()
            if not available_ports:
                time.sleep(1)
                continue
                
        port_name = available_ports[active_port_index]
        ser_conn = None
        
        try:
            ser_conn = serial.Serial(port_name, BAUD_RATE, timeout=0.01) # Low timeout for responsiveness
            print(f"Connected to {port_name} at {BAUD_RATE} baud.")
            ser_conn.reset_input_buffer()
            
            # Robust line reading buffer
            serial_buffer = b""
            
            while not switch_requested:
                if ser_conn.in_waiting:
                    # Read all available bytes
                    new_data = ser_conn.read(ser_conn.in_waiting)
                    serial_buffer += new_data
                    
                    # Process complete lines
                    while b'\n' in serial_buffer:
                        line_bytes, serial_buffer = serial_buffer.split(b'\n', 1)
                        line = line_bytes.decode('utf-8', errors='ignore').strip()
                        
                        if line:
                            parts = line.split(',')
                            if len(parts) >= 2:
                                try:
                                    channels_received = min(NUM_CHANNELS, len(parts) // 2)
                                    for i in range(channels_received):
                                        data_buffers[f'sig{i+1}'].append(float(parts[2*i]))
                                        data_buffers[f'env{i+1}'].append(float(parts[2*i+1]))
                                    
                                    for i in range(channels_received, NUM_CHANNELS):
                                        data_buffers[f'sig{i+1}'].append(0.0)
                                        data_buffers[f'env{i+1}'].append(0.0)
                                    
                                    last_valid_time = time.time()
                                    sample_count += 1
                                    
                                    # --- Run Classification in background thread ---
                                    if model is not None and sample_count >= classify_every_n and len(data_buffers['sig1']) >= class_window_size:
                                        sample_count = 0
                                        # Snapshot the window
                                        window = np.stack([
                                            np.array(list(data_buffers[f'sig{i+1}']))[-class_window_size:] for i in range(NUM_CHANNELS)
                                        ], axis=1)
                                        
                                        features = extract_features(window, sample_rate=SAMPLE_RATE_HZ)
                                        if normalizer and normalizer.mean is not None:
                                            features = normalizer.transform(features.reshape(1, -1))[0]
                                            
                                        with torch.no_grad():
                                            x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
                                            logits = model(x)
                                            probs = torch.softmax(logits, dim=-1)
                                            confidence, predicted = torch.max(probs, dim=-1)
                                            
                                        gesture_idx = predicted.item()
                                        classification_result['gesture_name'] = gesture_names.get(gesture_idx, f"CLASS {gesture_idx}")
                                        classification_result['confidence'] = confidence.item()
                                        classification_result['last_update'] = time.time()
                                        
                                except (ValueError, IndexError):
                                    pass
                else:
                    time.sleep(0.005)
                    
        except Exception as e:
            time.sleep(0.5)
            if time.time() - last_valid_time > 2.0:
                switch_requested = True
        finally:
            if ser_conn:
                try:
                    ser_conn.close()
                except:
                    pass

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
        num_features=checkpoint.get('num_features', 22),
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

# --- GUI Setup ---
app = QApplication(sys.argv)

# Check if ports exist
if not get_all_ports():
    QMessageBox.warning(None, "Warning", "No Serial Ports found! Connect your Arduino, the app will auto-connect.")

# Load classifier assets
model, normalizer, gesture_names, config = load_classification_assets()
class_window_size = config.get("window_size_samples", 30)

# Start background thread for reading serial data
thread = threading.Thread(target=serial_reader_thread, daemon=True)
thread.start()

# Main Window with Key Press Event
class MainWindow(QWidget):
    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_C:
            switch_port(manual=True)
        super().keyPressEvent(event)

main_widget = MainWindow()
main_widget.setWindowTitle("Real-Time EMG Signals & Gesture Indicator")
main_widget.resize(1000, 900)
main_widget.setStyleSheet("background-color: #121212;")
# Allow focus so key presses are registered
main_widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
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

colors_sig = ['#00E5FF', '#FF4081'] # Cyan, Pink
colors_env = ['#FFD740', '#69F0AE'] # Yellow, Green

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
    """Timer callback to update the plots and labels."""
    global last_valid_time
    
    # Auto-switch port if no valid packet received in 1.5 seconds
    if time.time() - last_valid_time > 1.5:
        switch_port(manual=False)
        
    # Update Plots
    for i in range(NUM_CHANNELS):
        sig_arr = np.array(data_buffers[f'sig{i+1}'])
        env_arr = np.array(data_buffers[f'env{i+1}'])
        curves_sig[i].setData(sig_arr)
        curves_env[i].setData(env_arr)

    # --- Classification Labels ---
    if model is not None:
        gesture_name = classification_result['gesture_name']
        conf = classification_result['confidence']
        
        # Update labels
        port_name = available_ports[active_port_index] if available_ports else "None"
        gesture_label.setText(f"{gesture_name.upper().replace('_', ' ')} [{port_name}]")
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
        gesture_label.setText("NO MODEL LOADED")
        gesture_label.setStyleSheet("color: #F44336; margin-top: 10px;")

# Setup Timer to update GUI at ~30 FPS
timer = QTimer()
timer.timeout.connect(update)
timer.start(30)

if __name__ == '__main__':
    print(f"Starting GUI with Gesture Indicator.")
    print("Press 'c' to manually switch COM ports.")
    main_widget.show()
    sys.exit(app.exec())

