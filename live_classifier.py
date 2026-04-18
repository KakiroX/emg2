"""
live_classifier.py
==================
Real-time EMG gesture recognition with command dispatch.

Reads single-channel EMG from Arduino, classifies gestures using the trained
model, and fires keyboard/mouse commands based on gesture_config.json.

Usage:
  python live_classifier.py
  python live_classifier.py --port COM3 --channel 0 --no-gui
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


def load_config(config_path: str = "gesture_config.json"):
    """Load gesture configuration."""
    with open(config_path, "r") as f:
        return json.load(f)


def load_model(config: dict):
    """Load the trained model and normalizer."""
    device = torch.device("cpu")  # Real-time inference on CPU

    # Choose user model or pre-trained model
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
        print("Run train_gesture_model.py first, or calibration.py for user-specific model.")
        sys.exit(1)

    # Load model
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model = GestureClassifier(
        num_features=checkpoint.get('num_features', 8),
        num_classes=checkpoint['num_classes'],
        seq_mode=checkpoint.get('seq_mode', False),
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Load normalizer
    normalizer = FeatureNormalizer()
    if os.path.exists(norm_path):
        normalizer.load(norm_path)
    else:
        print(f"Warning: Normalizer not found at {norm_path}, using raw features")

    # Load class names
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
    """Find Arduino serial port."""
    ports = serial.tools.list_ports.comports()
    if not ports:
        return None
    for port in ports:
        if "Arduino" in port.description or "CH340" in port.description:
            return port.device
    return ports[0].device


# ============================================================================
#  Command Dispatcher
# ============================================================================

class CommandDispatcher:
    """Fires keyboard/mouse commands based on detected gestures."""

    def __init__(self, config: dict):
        self.config = config
        self.gestures = config.get("gestures", {})
        self.keyboard = None
        self.mouse = None
        self._drawing = False

        try:
            from pynput.keyboard import Controller as KBController, Key
            from pynput.mouse import Controller as MouseController, Button
            self.keyboard = KBController()
            self.mouse = MouseController()
            self.Key = Key
            self.Button = Button
            print("  Keyboard/mouse control: ENABLED")
        except ImportError:
            print("  Warning: pynput not installed. Commands will be logged only.")
        except Exception as e:
            print(f"  Warning: Could not initialize input control: {e}")

    def execute(self, gesture_name: str):
        """Execute the command mapped to a gesture."""
        if gesture_name not in self.gestures:
            return

        gesture_cfg = self.gestures[gesture_name]
        command = gesture_cfg.get("command", "none")
        key_str = gesture_cfg.get("key")

        if command == "none" or command is None:
            # Stop drawing if we were
            if self._drawing and self.mouse:
                self.mouse.release(self.Button.left)
                self._drawing = False
            return

        if command == "draw":
            # Mouse down to draw
            if self.mouse and not self._drawing:
                self.mouse.press(self.Button.left)
                self._drawing = True
            return

        if command == "undo":
            # Release draw first
            if self._drawing and self.mouse:
                self.mouse.release(self.Button.left)
                self._drawing = False
            # Ctrl+Z
            if self.keyboard:
                self.keyboard.press(self.Key.ctrl)
                self.keyboard.press('z')
                self.keyboard.release('z')
                self.keyboard.release(self.Key.ctrl)
            return

        # Generic keyboard shortcut
        if key_str and self.keyboard:
            # Release draw first
            if self._drawing and self.mouse:
                self.mouse.release(self.Button.left)
                self._drawing = False
            self._press_shortcut(key_str)

    def release_all(self):
        """Release any held keys/buttons."""
        if self._drawing and self.mouse:
            self.mouse.release(self.Button.left)
            self._drawing = False

    def _press_shortcut(self, key_str: str):
        """Press a keyboard shortcut like 'ctrl+z' or 'a'."""
        if not self.keyboard:
            return
        parts = key_str.lower().split('+')
        keys = []
        for part in parts:
            part = part.strip()
            if part == 'ctrl':
                keys.append(self.Key.ctrl)
            elif part == 'alt':
                keys.append(self.Key.alt)
            elif part == 'shift':
                keys.append(self.Key.shift)
            elif part == 'enter':
                keys.append(self.Key.enter)
            elif part == 'space':
                keys.append(self.Key.space)
            elif part == 'esc':
                keys.append(self.Key.esc)
            elif part == 'tab':
                keys.append(self.Key.tab)
            elif part == 'delete':
                keys.append(self.Key.delete)
            elif part == 'backspace':
                keys.append(self.Key.backspace)
            else:
                keys.append(part)

        # Press in order, release in reverse
        for k in keys:
            self.keyboard.press(k)
        for k in reversed(keys):
            self.keyboard.release(k)


# ============================================================================
#  Live Classifier
# ============================================================================

class LiveClassifier:
    """Real-time EMG gesture classification engine for 3 channels."""

    def __init__(self, model, normalizer, gesture_names, config, channel_idx=0):
        self.model = model
        self.normalizer = normalizer
        self.gesture_names = gesture_names
        self.config = config
        self.channel_idx = channel_idx

        self.window_size = config.get("window_size_samples", 30)
        self.confidence_threshold = config.get("confidence_threshold", 0.65)
        self.debounce_ms = config.get("debounce_ms", 400)

        # Ring buffer for EMG samples (stores [sig1, sig2, sig3] vectors)
        self.buffer = collections.deque(maxlen=self.window_size)

        # State
        self.current_gesture = "rest"
        self.last_command_time = 0
        self.running = False

        # For GUI
        self.signal_buffer = collections.deque(
            np.zeros(500), maxlen=500
        )
        self.envelope_buffer = collections.deque(
            np.zeros(500), maxlen=500
        )

    def classify(self):
        """Classify current buffer contents."""
        if len(self.buffer) < self.window_size:
            return "rest", 0.0

        # Buffer is list of [sig1, sig2, sig3], convert to 2D array (window_size, 3)
        window = np.array(self.buffer, dtype=np.float32)
        features = extract_features(window, sample_rate=150.0)

        # Normalize
        if self.normalizer.mean is not None:
            features = self.normalizer.transform(features.reshape(1, -1))[0]

        # Inference
        with torch.no_grad():
            x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
            logits = self.model(x)
            probs = torch.softmax(logits, dim=-1)
            confidence, predicted = torch.max(probs, dim=-1)

        class_idx = predicted.item()
        conf = confidence.item()

        gesture_name = self.gesture_names.get(class_idx, f"class_{class_idx}")
        return gesture_name, conf

    def serial_reader(self, port_name: str):
        """Background thread: read serial data and classify with auto-reconnect."""
        classify_interval = 0.05  # Classify every 50ms
        last_classify = 0
        ser = None

        def connect():
            try:
                s = serial.Serial(port_name, BAUD_RATE, timeout=0.01)
                print(f"Connected to {port_name}")
                s.reset_input_buffer()
                return s
            except Exception as e:
                return None

        serial_buffer = b""

        while self.running:
            if ser is None or not ser.is_open:
                ser = connect()
                if ser is None:
                    time.sleep(1)
                    continue
                serial_buffer = b""

            try:
                if ser.in_waiting:
                    serial_buffer += ser.read(ser.in_waiting)
                    
                    while b'\n' in serial_buffer:
                        line_bytes, serial_buffer = serial_buffer.split(b'\n', 1)
                        line = line_bytes.decode('utf-8', errors='ignore').strip()
                        
                        if not line:
                            continue
                        parts = line.split(',')
                        # Expecting format: Sig1,Env1,Sig2,Env2
                        if len(parts) >= 4:
                            try:
                                sig1 = float(parts[0])
                                sig2 = float(parts[2])
                                
                                # For plotting (channel 1)
                                env1 = float(parts[1])
                                self.signal_buffer.append(sig1)
                                self.envelope_buffer.append(env1)
                                
                                # Store both channels
                                self.buffer.append([sig1, sig2])
                            except ValueError:
                                pass
                else:
                    time.sleep(0.005)
                
                # Periodic classification
                now = time.time()
                if now - last_classify >= classify_interval:
                    last_classify = now
                    gesture, confidence = self.classify()

                    if confidence >= self.confidence_threshold:
                        elapsed_ms = (now - self.last_command_time) * 1000
                        if gesture != self.current_gesture and elapsed_ms > self.debounce_ms:
                            self.current_gesture = gesture
                            self.last_command_time = now
                    elif self.current_gesture != "rest":
                        self.current_gesture = "rest"
                        
            except (serial.SerialException, OSError):
                print(f"Lost connection to {port_name}. Reconnecting...")
                if ser: ser.close()
                ser = None
                time.sleep(1)
            except Exception as e:
                print(f"Error in serial reader: {e}")
                time.sleep(0.1)

        if ser: ser.close()

    def run_console(self, port_name: str, dispatcher: CommandDispatcher):
        """Run in console mode (no GUI)."""
        self.running = True

        # Start serial reader thread
        thread = threading.Thread(target=self.serial_reader, args=(port_name,),
                                  daemon=True)
        thread.start()

        print("\nLive classification started! Press Ctrl+C to stop.")
        print("-" * 50)

        prev_gesture = None
        try:
            while self.running:
                if self.current_gesture != prev_gesture:
                    gesture, conf = self.classify()
                    print(f"  Gesture: {self.current_gesture:20s} "
                          f"(confidence: {conf:.2f})")
                    dispatcher.execute(self.current_gesture)
                    prev_gesture = self.current_gesture
                time.sleep(0.05)
        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            self.running = False
            dispatcher.release_all()

    def run_gui(self, port_name: str, dispatcher: CommandDispatcher):
        """Run with real-time PyQtGraph visualization."""
        import pyqtgraph as pg
        from PyQt6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget
        from PyQt6.QtCore import QTimer, Qt
        from PyQt6.QtGui import QFont

        self.running = True

        # Start serial reader thread
        thread = threading.Thread(target=self.serial_reader, args=(port_name,),
                                  daemon=True)
        thread.start()

        app = QApplication(sys.argv)
        pg.setConfigOptions(antialias=True)

        # Main window
        main_widget = QWidget()
        main_widget.setWindowTitle("EMG Gesture Classifier")
        main_widget.setStyleSheet("background-color: #121212;")
        layout = QVBoxLayout()
        main_widget.setLayout(layout)

        # Gesture label
        gesture_label = QLabel("Waiting for data...")
        gesture_label.setFont(QFont("Consolas", 28, QFont.Weight.Bold))
        gesture_label.setStyleSheet("color: #00E5FF; padding: 10px;")
        gesture_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(gesture_label)

        # Confidence label
        conf_label = QLabel("")
        conf_label.setFont(QFont("Consolas", 14))
        conf_label.setStyleSheet("color: #69F0AE; padding: 5px;")
        conf_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(conf_label)

        # Command label
        cmd_label = QLabel("")
        cmd_label.setFont(QFont("Consolas", 14))
        cmd_label.setStyleSheet("color: #FFD740; padding: 5px;")
        cmd_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(cmd_label)

        # EMG Plot
        plot_widget = pg.PlotWidget(title="EMG Signal (Live)")
        plot_widget.setBackground('#1E1E1E')
        plot_widget.showGrid(x=True, y=True, alpha=0.3)
        plot_widget.setLabel('left', 'Amplitude')
        plot_widget.setLabel('bottom', 'Samples')
        plot_widget.setYRange(-512, 512)
        layout.addWidget(plot_widget)

        sig_curve = plot_widget.plot(pen=pg.mkPen('#00E5FF', width=1.5),
                                     name='Signal')
        env_curve = plot_widget.plot(pen=pg.mkPen('#FF4081', width=3),
                                     name='Envelope')

        # Gesture mapping display
        mapping_text = "Commands: "
        gestures = self.config.get("gestures", {})
        for name, info in gestures.items():
            cmd = info.get("command", "none")
            if cmd != "none":
                mapping_text += f"  [{name} → {cmd}]  "
        mapping_label = QLabel(mapping_text)
        mapping_label.setStyleSheet("color: #888; font-size: 11px; padding: 5px;")
        mapping_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(mapping_label)

        prev_gesture = [None]

        def update():
            sig_arr = np.array(self.signal_buffer)
            env_arr = np.array(self.envelope_buffer)
            sig_curve.setData(sig_arr)
            env_curve.setData(env_arr)

            gesture = self.current_gesture
            _, conf = self.classify()

            gesture_label.setText(f"🤚 {gesture.upper().replace('_', ' ')}")
            conf_label.setText(f"Confidence: {conf:.1%}")

            # Show command info
            if gesture in gestures:
                cmd = gestures[gesture].get("command", "none")
                desc = gestures[gesture].get("description", "")
                cmd_label.setText(f"Command: {cmd} — {desc}")
            else:
                cmd_label.setText("")

            # Fire commands
            if gesture != prev_gesture[0]:
                dispatcher.execute(gesture)
                prev_gesture[0] = gesture

                # Color coding
                if gesture == "rest":
                    gesture_label.setStyleSheet("color: #888; padding: 10px;")
                elif gesture == "fist":
                    gesture_label.setStyleSheet("color: #00E5FF; padding: 10px;")
                elif gesture == "open_hand":
                    gesture_label.setStyleSheet("color: #FF4081; padding: 10px;")
                else:
                    gesture_label.setStyleSheet("color: #69F0AE; padding: 10px;")

        timer = QTimer()
        timer.timeout.connect(update)
        timer.start(50)  # 20 FPS

        main_widget.resize(900, 600)
        main_widget.show()

        def on_close():
            self.running = False
            dispatcher.release_all()

        app.aboutToQuit.connect(on_close)
        sys.exit(app.exec())


# ============================================================================
#  Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Live EMG Gesture Classifier")
    parser.add_argument("--port", type=str, default=None,
                        help="Serial port (auto-detect if not specified)")
    parser.add_argument("--channel", type=int, default=0,
                        help="EMG channel index (0, 1, or 2)")
    parser.add_argument("--config", type=str, default="gesture_config.json",
                        help="Path to gesture config JSON")
    parser.add_argument("--no-gui", action="store_true",
                        help="Run in console mode without GUI")
    parser.add_argument("--no-commands", action="store_true",
                        help="Disable keyboard/mouse command dispatch")

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Load model
    print("Loading model...")
    model, normalizer, gesture_names = load_model(config)
    print(f"  Model loaded: {len(gesture_names)} classes")
    print(f"  Classes: {gesture_names}")

    # Auto-detect port
    port = args.port or auto_detect_port()
    if not port:
        print("ERROR: No serial port found! Connect your Arduino.")
        sys.exit(1)
    print(f"  Port: {port}")

    # Command dispatcher
    if args.no_commands:
        print("  Command dispatch: DISABLED")

    dispatcher = CommandDispatcher(config) if not args.no_commands else CommandDispatcher({"gestures": {}})

    # Create classifier
    classifier = LiveClassifier(
        model, normalizer, gesture_names, config,
        channel_idx=args.channel
    )

    print(f"\nGesture-to-command mapping:")
    for name, info in config.get("gestures", {}).items():
        cmd = info.get("command", "none")
        desc = info.get("description", "")
        print(f"  {name:20s} -> {cmd:15s} ({desc})")

    print("")

    # Run
    if args.no_gui:
        classifier.run_console(port, dispatcher)
    else:
        classifier.run_gui(port, dispatcher)


if __name__ == "__main__":
    main()
