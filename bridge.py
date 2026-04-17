"""
bridge.py — BLE-to-Serial Bridge for EMG Robotic Hand
======================================================

Connects to the ESP32-C3 EMG acquisition board via BLE (Nordic UART Service)
and forwards HandCommand packets to the Arduino UNO over USB Serial.

Architecture:
    ESP32-C3 ──BLE──▶ This script ──USB Serial──▶ Arduino UNO

Usage:
    python bridge.py                          # Auto-detect both devices
    python bridge.py --port COM3              # Specify Arduino serial port
    python bridge.py --ble-name EMG_Wear      # Specify BLE device name
    python bridge.py --log                    # Enable packet logging to file

Requirements:
    pip install bleak pyserial
"""

import asyncio
import argparse
import logging
import signal
import struct
import sys
import time
from datetime import datetime
from pathlib import Path

import serial
import serial.tools.list_ports
from bleak import BleakClient, BleakScanner

# ---------------------------------------------------------------------------
#  Constants — must match config.h
# ---------------------------------------------------------------------------
BLE_DEVICE_NAME     = "EMG_Wear"
NUS_SERVICE_UUID    = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
NUS_TX_CHAR_UUID    = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"  # ESP32 → laptop
NUS_RX_CHAR_UUID    = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"  # laptop → ESP32

HAND_CMD_HEADER     = 0xA5
SERIAL_BAUD         = 115200
SERVO_COUNT         = 6
EMG_CHANNEL_COUNT   = 4

# HandCommand struct: header(1) + angles(6) + emg_raw(4*2) + checksum(1) = 16 bytes
HAND_CMD_SIZE       = 1 + SERVO_COUNT + (EMG_CHANNEL_COUNT * 2) + 1
HAND_CMD_FORMAT     = f"<B{SERVO_COUNT}B{EMG_CHANNEL_COUNT}HB"

# ---------------------------------------------------------------------------
#  Logging Setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("bridge")


# ---------------------------------------------------------------------------
#  Auto-detect Arduino Serial Port
# ---------------------------------------------------------------------------
def find_arduino_port() -> str | None:
    """Try to auto-detect an Arduino UNO on a serial port."""
    ports = serial.tools.list_ports.comports()
    for p in ports:
        desc = (p.description or "").lower()
        mfr  = (p.manufacturer or "").lower()
        # Common identifiers for Arduino UNO
        if any(kw in desc for kw in ["arduino", "ch340", "ftdi", "usb-serial", "uno"]):
            return p.device
        if any(kw in mfr for kw in ["arduino", "wch", "ftdi"]):
            return p.device
    # If only one port available, use it
    if len(ports) == 1:
        return ports[0].device
    return None


def list_serial_ports():
    """Print all available serial ports for debugging."""
    ports = serial.tools.list_ports.comports()
    if not ports:
        log.warning("No serial ports found")
        return
    log.info("Available serial ports:")
    for p in ports:
        log.info(f"  {p.device} — {p.description} [{p.manufacturer or 'unknown'}]")


# ---------------------------------------------------------------------------
#  Packet Parser / Logger
# ---------------------------------------------------------------------------
def parse_hand_command(data: bytes) -> dict | None:
    """Parse a HandCommand packet, return dict or None if invalid."""
    if len(data) != HAND_CMD_SIZE:
        return None
    if data[0] != HAND_CMD_HEADER:
        return None

    # Verify checksum (XOR of all bytes except the last)
    expected_cs = 0
    for b in data[:-1]:
        expected_cs ^= b
    if expected_cs != data[-1]:
        return None

    unpacked = struct.unpack(HAND_CMD_FORMAT, data)
    header = unpacked[0]
    angles = list(unpacked[1:1 + SERVO_COUNT])
    emg_raw = list(unpacked[1 + SERVO_COUNT:1 + SERVO_COUNT + EMG_CHANNEL_COUNT])
    checksum = unpacked[-1]

    return {
        "header": header,
        "angles": angles,
        "emg_raw": emg_raw,
        "checksum": checksum,
    }


# ---------------------------------------------------------------------------
#  Bridge Core
# ---------------------------------------------------------------------------
class EMGBridge:
    def __init__(self, serial_port: str, ble_name: str, log_file: Path | None = None):
        self.serial_port = serial_port
        self.ble_name = ble_name
        self.log_file = log_file
        self.ser: serial.Serial | None = None
        self.ble_client: BleakClient | None = None
        self.running = False
        self.packets_forwarded = 0
        self.packets_dropped = 0
        self.last_stats_time = time.time()
        self._log_fh = None

    async def start(self):
        """Main entry point — connect BLE and Serial, then bridge."""
        self.running = True

        # Open log file if requested
        if self.log_file:
            self._log_fh = open(self.log_file, "w")
            self._log_fh.write("timestamp,angles,emg_raw\n")
            log.info(f"Logging packets to {self.log_file}")

        # Connect serial first (fast, will fail fast if wrong port)
        self._connect_serial()

        # Scan and connect BLE
        await self._connect_ble()

        log.info("=" * 50)
        log.info(" Bridge active — forwarding packets")
        log.info("=" * 50)

        # Keep running until interrupted
        try:
            while self.running:
                await asyncio.sleep(1.0)
                self._print_stats()

                # Check if BLE is still connected
                if self.ble_client and not self.ble_client.is_connected:
                    log.warning("BLE disconnected — attempting reconnect...")
                    await self._connect_ble()
        except asyncio.CancelledError:
            pass
        finally:
            await self.stop()

    async def stop(self):
        """Clean shutdown."""
        self.running = False
        log.info("Shutting down bridge...")

        if self.ble_client and self.ble_client.is_connected:
            await self.ble_client.disconnect()
            log.info("BLE disconnected")

        if self.ser and self.ser.is_open:
            self.ser.close()
            log.info("Serial port closed")

        if self._log_fh:
            self._log_fh.close()
            log.info("Log file closed")

    def _connect_serial(self):
        """Open the Arduino serial port."""
        log.info(f"Opening serial port {self.serial_port} @ {SERIAL_BAUD} baud...")
        try:
            self.ser = serial.Serial(
                port=self.serial_port,
                baudrate=SERIAL_BAUD,
                timeout=0.1,
                write_timeout=1.0,
            )
            # Wait for Arduino to reset after serial connection
            time.sleep(2.0)
            # Flush any boot messages
            self.ser.reset_input_buffer()
            log.info(f"Serial connected: {self.serial_port}")
        except serial.SerialException as e:
            log.error(f"Failed to open serial port: {e}")
            list_serial_ports()
            sys.exit(1)

    async def _connect_ble(self):
        """Scan for and connect to the ESP32-C3 BLE device."""
        log.info(f"Scanning for BLE device '{self.ble_name}'...")

        device = None
        for attempt in range(3):
            devices = await BleakScanner.discover(timeout=5.0)
            for d in devices:
                if d.name and self.ble_name in d.name:
                    device = d
                    break
            if device:
                break
            log.warning(f"  Scan attempt {attempt + 1}/3 — not found, retrying...")

        if not device:
            log.error(f"Could not find BLE device '{self.ble_name}'")
            log.info("Nearby BLE devices:")
            devices = await BleakScanner.discover(timeout=5.0)
            for d in devices:
                log.info(f"  {d.name or '(unnamed)'} — {d.address}")
            sys.exit(1)

        log.info(f"Found: {device.name} ({device.address})")
        log.info("Connecting...")

        self.ble_client = BleakClient(device.address)
        await self.ble_client.connect()

        if not self.ble_client.is_connected:
            log.error("BLE connection failed")
            sys.exit(1)

        log.info("BLE connected!")

        # Subscribe to TX notifications (ESP32 → laptop)
        await self.ble_client.start_notify(NUS_TX_CHAR_UUID, self._on_ble_data)
        log.info("Subscribed to BLE UART TX notifications")

    def _on_ble_data(self, sender, data: bytearray):
        """Callback when data arrives via BLE from the ESP32-C3."""
        if len(data) != HAND_CMD_SIZE:
            log.debug(f"Ignoring BLE data of unexpected size: {len(data)}")
            return

        # Parse for validation and logging
        cmd = parse_hand_command(bytes(data))
        if cmd is None:
            self.packets_dropped += 1
            return

        # Forward raw bytes directly to Arduino
        try:
            if self.ser and self.ser.is_open:
                self.ser.write(data)
                self.packets_forwarded += 1
            else:
                self.packets_dropped += 1
        except serial.SerialException as e:
            log.error(f"Serial write error: {e}")
            self.packets_dropped += 1

        # Log if enabled
        if self._log_fh:
            ts = datetime.now().isoformat(timespec='milliseconds')
            angles_str = ",".join(str(a) for a in cmd["angles"])
            emg_str = ",".join(str(e) for e in cmd["emg_raw"])
            self._log_fh.write(f"{ts},{angles_str},{emg_str}\n")

    def _print_stats(self):
        """Print throughput stats every 5 seconds."""
        now = time.time()
        if now - self.last_stats_time >= 5.0:
            elapsed = now - self.last_stats_time
            rate = self.packets_forwarded / elapsed if elapsed > 0 else 0
            log.info(
                f"[STATS] fwd: {self.packets_forwarded} | "
                f"drop: {self.packets_dropped} | "
                f"rate: {rate:.1f} pkt/s | "
                f"BLE: {'OK' if self.ble_client and self.ble_client.is_connected else 'DISC'}"
            )
            self.packets_forwarded = 0
            self.packets_dropped = 0
            self.last_stats_time = now


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="BLE-to-Serial bridge for EMG Robotic Hand",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python bridge.py                        # Auto-detect everything
    python bridge.py --port COM3            # Specify Arduino port
    python bridge.py --ble-name EMG_Wear    # Specify BLE name
    python bridge.py --log                  # Enable data logging
    python bridge.py --list-ports           # List serial ports and exit
        """
    )
    parser.add_argument("--port", "-p", type=str, default=None,
                        help="Arduino serial port (e.g. COM3, /dev/ttyACM0)")
    parser.add_argument("--ble-name", "-b", type=str, default=BLE_DEVICE_NAME,
                        help=f"BLE device name to connect to (default: {BLE_DEVICE_NAME})")
    parser.add_argument("--log", "-l", action="store_true",
                        help="Log packets to a timestamped CSV file")
    parser.add_argument("--list-ports", action="store_true",
                        help="List available serial ports and exit")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable debug logging")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.list_ports:
        list_serial_ports()
        sys.exit(0)

    # Determine serial port
    port = args.port
    if port is None:
        log.info("Auto-detecting Arduino serial port...")
        port = find_arduino_port()
        if port is None:
            log.error("Could not auto-detect Arduino. Use --port to specify.")
            list_serial_ports()
            sys.exit(1)
        log.info(f"Auto-detected Arduino on {port}")

    # Determine log file
    log_file = None
    if args.log:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = Path(f"emg_log_{ts}.csv")

    # Create and run bridge
    bridge = EMGBridge(
        serial_port=port,
        ble_name=args.ble_name,
        log_file=log_file,
    )

    # Handle Ctrl+C gracefully
    loop = asyncio.new_event_loop()

    def _signal_handler():
        bridge.running = False

    if sys.platform != "win32":
        loop.add_signal_handler(signal.SIGINT, _signal_handler)
        loop.add_signal_handler(signal.SIGTERM, _signal_handler)

    try:
        loop.run_until_complete(bridge.start())
    except KeyboardInterrupt:
        log.info("Interrupted by user")
        loop.run_until_complete(bridge.stop())
    finally:
        loop.close()


if __name__ == "__main__":
    main()
