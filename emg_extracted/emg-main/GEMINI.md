# EMG Wear - Arduino UNO Workspace Guide

This workspace is optimized for **Arduino UNO** compatibility throughout.

## Project Architecture (Updated)

The system now operates using Arduino UNOs for both data acquisition and mechanical control:

1.  **EMG Standalone (`emg_standalone/`)**: An Arduino UNO reads 3 analog EMG channels (A0, A1, A2) from BioAmp EXG Pills. It performs real-time bandpass filtering and envelope extraction, then outputs the raw signal and envelope for all channels via Serial (CSV format).
2.  **Robotic Hand (`robotic_hand/`)**: A second Arduino UNO (or the same one if logic is combined) receives servo commands via Serial and drives the 6-DOF robotic hand.
3.  **Laptop (`bridge.py`)**: Can be used to bridge the Serial output of the EMG acquisition to the Serial input of the Robotic Hand, potentially performing higher-level mapping or gesture recognition.

## Folder Structure

```text
EMG_Wear/
├── config.h               (Master shared configuration)
├── sync_config.ps1        (Helper to sync config.h to sketch folders)
├── bridge.py              (Python Serial-to-Serial bridge)
│
├── emg_standalone/        (3-Channel EMG Acquisition for UNO)
│   ├── emg_standalone.ino
│   └── config.h           (Copy of master)
│
├── robotic_hand/          (Arduino UNO Hand Firmware)
│   ├── robotic_hand.ino
│   └── config.h           (Copy of master)
│
└── servo_debug/           (Arduino UNO Servo Debug)
    ├── servo_debug.ino
    └── config.h           (Copy of master)
```

## Configuration (3-Channel Setup)

The system is configured in `config.h` for:
*   **3 EMG Channels**: Pins A0, A1, and A2.
*   **115200 Baud**: Standard serial communication.
*   **6 Servos**: PWM pins 3, 5, 6, 9, 10, 11.

## How to Sync Changes

If you modify the root `config.h`, you **must** run the sync script to update the local copies in each Arduino folder:
```powershell
.\sync_config.ps1
```

## Flashing Instructions

1.  Open the desired `.ino` file in the **Arduino IDE**.
2.  Select **Board: Arduino Uno**.
3.  Select the correct **Port**.
4.  Ensure `config.h` is present in the sketch folder.
5.  Click **Upload**.

For the `emg_standalone` sketch, you can open the **Serial Plotter** (Ctrl+Shift+L) to see all 3 EMG signals and their envelopes in real-time.
