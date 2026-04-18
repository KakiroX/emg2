import serial
import time

try:
    ser = serial.Serial('COM6', 115200, timeout=2)
    print("Connecting to COM6...")
    time.sleep(3) # Wait for ESP32 to reboot/stabilize
    ser.reset_input_buffer()
    print("Reading... (10 lines)")
    
    lines_read = 0
    while lines_read < 10:
        line = ser.readline().decode('utf-8', errors='ignore').strip()
        if line:
            print(f"Line {lines_read + 1}: {line}")
            lines_read += 1
    ser.close()
except Exception as e:
    print(f"Error: {e}")
