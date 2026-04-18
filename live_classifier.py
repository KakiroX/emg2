"""
live_classifier.py
==================
Real-time EMG gesture recognition + IMU mouse control.

- Moves mouse cursor using IMU (Accelerometer tilt via AX/AY).
- Toggles 'Draw' (D) with 'pinch' gesture.
- Toggles 'Erase' (E) with 'fist' gesture.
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

from gesture_model import GestureClassifier, FeatureNormalizer, extract_features

# ============================================================================
#  Configuration
# ============================================================================
BAUD_RATE = 115200
MOUSE_SENSITIVITY = 3.5    # Decreased from 5.0 for slower movement
VELOCITY_SMOOTHING = 0.05  # Decreased from 0.15 for much heavier, buttery smoothing

def load_config(config_path: str = "gesture_config.json"):
    with open(config_path, "r") as f:
        return json.load(f)

def load_model(config: dict):
    device = torch.device("cpu")
    if config.get("use_user_model", False):
        model_path = config.get("user_model_path", "models/gesture_classifier_user.pth")
        norm_path = config.get("user_normalizer_path", "models/feature_normalizer_user.npz")
        classes_path = "models/user_gesture_classes.json"
    else:
        model_path = config.get("model_path", "models/gesture_classifier.pth")
        norm_path = config.get("normalizer_path", "models/feature_normalizer.npz")
        classes_path = "models/gesture_classes.json"

    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at {model_path}")
        sys.exit(1)

    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model = GestureClassifier(
        num_features=checkpoint.get('num_features', 44),
        num_classes=checkpoint['num_classes'],
        seq_mode=checkpoint.get('seq_mode', False),
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    normalizer = FeatureNormalizer()
    if os.path.exists(norm_path):
        normalizer.load(norm_path)

    gesture_names = {}
    if os.path.exists(classes_path):
        with open(classes_path, "r") as f:
            classes_info = json.load(f)
        if "gesture_names" in classes_info:
            gesture_names = {int(k): v for k, v in classes_info["gesture_names"].items()}
        elif "label_map" in classes_info:
            gesture_names = {v: k for k, v in classes_info["label_map"].items()}

    return model, normalizer, gesture_names

def auto_detect_port():
    ports = serial.tools.list_ports.comports()
    for port in ports:
        if any(kw in port.description for kw in ["Arduino", "CH340", "USB"]):
            return port.device
    return ports[0].device if ports else None

# ============================================================================
#  Command Dispatcher
# ============================================================================

class CommandDispatcher:
    def __init__(self, config: dict):
        self.config = config
        self.gestures = config.get("gestures", {})
        try:
            from pynput.keyboard import Controller as KBController
            from pynput.mouse import Controller as MouseController
            self.keyboard = KBController()
            self.mouse = MouseController()
            print("  Input control: ENABLED")
        except ImportError:
            self.keyboard = None
            self.mouse = None
            print("  Warning: pynput not installed.")

    def execute(self, gesture_name: str):
        if not self.keyboard: return
        
        # Mapping: pinch -> 'd' (draw), fist -> 'e' (erase)
        if gesture_name == "pinch":
            print("  [ACTION] Toggle DRAW (D)")
            self.keyboard.press('d')
            self.keyboard.release('d')
        elif gesture_name == "fist":
            print("  [ACTION] Toggle ERASE (E)")
            self.keyboard.press('e')
            self.keyboard.release('e')

    def move_mouse(self, dx, dy):
        if self.mouse:
            self.mouse.move(dx, dy)

# ============================================================================
#  Live Classifier
# ============================================================================

class LiveClassifier:
    def __init__(self, model, normalizer, gesture_names, config):
        self.model = model
        self.normalizer = normalizer
        self.gesture_names = gesture_names
        self.config = config

        self.window_size = config.get("window_size_samples", 30)
        self.confidence_threshold = 0.75 # Increased for more stability
        self.debounce_ms = config.get("debounce_ms", 600) # Increased debounce

        self.buffer = collections.deque(maxlen=self.window_size)
        self.current_gesture = "rest"
        self.last_command_time = 0
        self.running = False
        
        # Stability counters
        self.last_raw_gesture = "rest"
        self.consecutive_count = 0
        self.required_consecutive = 5 # Must see the same gesture for 5 frames (~250ms)

    def classify(self):
        if len(self.buffer) < self.window_size:
            return "rest", 0.0
        window = np.array(self.buffer, dtype=np.float32)
        features = extract_features(window, sample_rate=150.0)
        if self.normalizer.mean is not None:
            features = self.normalizer.transform(features.reshape(1, -1))[0]
        with torch.no_grad():
            x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
            logits = self.model(x)
            probs = torch.softmax(logits, dim=-1)
            confidence, predicted = torch.max(probs, dim=-1)
        return self.gesture_names.get(predicted.item(), "unknown"), confidence.item()

    def serial_reader(self, port_name: str, dispatcher: CommandDispatcher):
        classify_interval = 0.05
        last_classify = 0
        last_log_time = 0
        ser = None
        serial_buffer = b""
        
        # Keep track of last IMU values for logging
        current_imu = {"vx": 0.0, "vy": 0.0}
        
        # Sub-pixel smoothing variables
        smoothed_vx = 0.0
        smoothed_vy = 0.0
        remainder_dx = 0.0
        remainder_dy = 0.0

        while self.running:
            if ser is None or not ser.is_open:
                try:
                    ser = serial.Serial(port_name, BAUD_RATE, timeout=0.01)
                    print(f"Connected to {port_name}")
                except:
                    time.sleep(1); continue

            try:
                if ser.in_waiting:
                    serial_buffer += ser.read(ser.in_waiting)
                    while b'\n' in serial_buffer:
                        line_bytes, serial_buffer = serial_buffer.split(b'\n', 1)
                        line = line_bytes.decode('utf-8', errors='ignore').strip()
                        parts = line.split(',')
                        
                        # Expected: sig1, env1, sig2, env2, vx, vy
                        if len(parts) >= 6:
                            # 1. Update Current IMU State
                            try:
                                # Data from Arduino is now velocity in m/s (floats)
                                raw_vx = float(parts[4])
                                raw_vy = float(parts[5])
                                current_imu["vx"] = raw_vx
                                current_imu["vy"] = raw_vy
                                
                                # Smooth the incoming velocity (Exponential Moving Average)
                                smoothed_vx += (raw_vx - smoothed_vx) * VELOCITY_SMOOTHING
                                smoothed_vy += (raw_vy - smoothed_vy) * VELOCITY_SMOOTHING
                                
                                # Calculate raw float pixels to move this frame
                                raw_dx = smoothed_vx * MOUSE_SENSITIVITY
                                raw_dy = -smoothed_vy * MOUSE_SENSITIVITY
                                
                                # Accumulate sub-pixels
                                remainder_dx += raw_dx
                                remainder_dy += raw_dy
                                
                                # Extract integer pixels to move right now
                                move_dx = int(remainder_dx)
                                move_dy = int(remainder_dy)
                                
                                if move_dx != 0 or move_dy != 0:
                                    dispatcher.move_mouse(move_dx, move_dy)
                                    # Subtract the pixels we just moved from the accumulator
                                    remainder_dx -= move_dx
                                    remainder_dy -= move_dy
                            except ValueError: pass

                            # 2. EMG Buffer
                            try:
                                self.buffer.append([float(parts[0]), float(parts[2])])
                            except ValueError: pass

                # 3. Gesture Classification
                now = time.time()
                if now - last_classify >= classify_interval:
                    last_classify = now
                    gesture, conf = self.classify()
                    
                    # Confidence filter
                    if conf < self.confidence_threshold:
                        gesture = "rest"
                    
                    # Consecutive frame counter (Voting)
                    if gesture == self.last_raw_gesture:
                        self.consecutive_count += 1
                    else:
                        self.last_raw_gesture = gesture
                        self.consecutive_count = 1
                    
                    # Only switch state if seen for X consecutive frames
                    if self.consecutive_count >= self.required_consecutive:
                        if gesture != self.current_gesture:
                            # Debounce check for tool toggle
                            if (now - self.last_command_time) * 1000 > self.debounce_ms:
                                if gesture != "rest":
                                    dispatcher.execute(gesture)
                                    self.last_command_time = now
                                self.current_gesture = gesture
                    elif self.current_gesture != "rest" and gesture == "rest":
                        # Fast-reset to rest if signal drops (optional, for safety)
                        # self.current_gesture = "rest"
                        pass
                
                # 4. Periodic Debug Logging (Every 500ms)
                if now - last_log_time >= 0.5:
                    last_log_time = now
                    print(f"[LOG] State: {self.current_gesture:8s} | "
                          f"Vel[m/s]: ({current_imu['vx']:.3f}, {current_imu['vy']:.3f})")

            except Exception as e:
                print(f"Error: {e}")
                ser = None; time.sleep(1)

    def run(self, port_name, dispatcher):
        self.running = True
        thread = threading.Thread(target=self.serial_reader, args=(port_name, dispatcher), daemon=True)
        thread.start()
        print("\nLive control active! Move MPU6050 to control mouse.")
        print("Pinch -> Draw Toggle | Fist -> Erase Toggle\n")
        try:
            while self.running: time.sleep(0.1)
        except KeyboardInterrupt:
            self.running = False

if __name__ == "__main__":
    config = load_config()
    model, normalizer, names = load_model(config)
    port = auto_detect_port()
    if not port: print("No Arduino found!"); sys.exit(1)
    dispatcher = CommandDispatcher(config)
    classifier = LiveClassifier(model, normalizer, names, config)
    classifier.run(port, dispatcher)
