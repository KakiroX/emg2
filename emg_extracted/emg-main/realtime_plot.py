import sys
import time
import threading
import collections
import serial
import serial.tools.list_ports
import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import QApplication, QMessageBox

# --- Configuration ---
BAUD_RATE = 115200
WINDOW_SIZE = 500  # Number of samples to show on screen (~3.3 seconds at 150Hz)
NUM_CHANNELS = 3

# Data buffers (thread-safe-ish via GIL and deque atomic appends)
# We store raw signal and envelope for each channel
data_buffers = {
    'sig1': collections.deque(np.zeros(WINDOW_SIZE), maxlen=WINDOW_SIZE),
    'env1': collections.deque(np.zeros(WINDOW_SIZE), maxlen=WINDOW_SIZE),
    'sig2': collections.deque(np.zeros(WINDOW_SIZE), maxlen=WINDOW_SIZE),
    'env2': collections.deque(np.zeros(WINDOW_SIZE), maxlen=WINDOW_SIZE),
    'sig3': collections.deque(np.zeros(WINDOW_SIZE), maxlen=WINDOW_SIZE),
    'env3': collections.deque(np.zeros(WINDOW_SIZE), maxlen=WINDOW_SIZE),
}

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

        while True:
            if ser.in_waiting:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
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
                    except ValueError:
                        pass # Ignore garbled lines
    except Exception as e:
        print(f"Serial Error: {e}")

# --- GUI Setup ---
app = QApplication(sys.argv)

port = auto_detect_serial_port()
if not port:
    QMessageBox.critical(None, "Error", "No Serial Ports found! Please connect your Arduino UNO.")
    sys.exit(1)

# Start background thread for reading serial data
thread = threading.Thread(target=serial_reader_thread, args=(port,), daemon=True)
thread.start()

# Setup PyQtGraph Window
pg.setConfigOptions(antialias=True)
win = pg.GraphicsLayoutWidget(show=True, title="Real-Time EMG Signals")
win.resize(1000, 800)
win.setBackground('#121212') # Dark sleek background

plots = []
curves_sig = []
curves_env = []

colors_sig = ['#00E5FF', '#69F0AE', '#FF4081'] # Cyan, Mint, Pink for raw signals
colors_env = ['#FFD740', '#FFAB40', '#E040FB'] # Yellow, Orange, Purple for envelopes

for i in range(NUM_CHANNELS):
    p = win.addPlot(title=f"EMG Channel {i+1}")
    p.showGrid(x=True, y=True, alpha=0.3)
    p.setLabel('left', 'Amplitude', units='V')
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
    """Timer callback to update the plots from the data buffers."""
    # Convert deques to arrays once per frame
    sig1_arr = np.array(data_buffers['sig1'])
    env1_arr = np.array(data_buffers['env1'])
    sig2_arr = np.array(data_buffers['sig2'])
    env2_arr = np.array(data_buffers['env2'])
    sig3_arr = np.array(data_buffers['sig3'])
    env3_arr = np.array(data_buffers['env3'])

    # Update CH1
    curves_sig[0].setData(sig1_arr)
    curves_env[0].setData(env1_arr)
    
    # Update CH2
    curves_sig[1].setData(sig2_arr)
    curves_env[1].setData(env2_arr)
    
    # Update CH3
    curves_sig[2].setData(sig3_arr)
    curves_env[2].setData(env3_arr)

# Setup Timer to update GUI at ~30 FPS
timer = pg.QtCore.QTimer()
timer.timeout.connect(update)
timer.start(30)

if __name__ == '__main__':
    print(f"Starting GUI. Listening on {port}...")
    sys.exit(app.exec())
