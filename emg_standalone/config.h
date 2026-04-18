/*
 * config.h — Shared configuration for EMG-Controlled Robotic Hand + MPU6050
 * Mouse
 *
 * Updated for purely Arduino UNO compatibility.
 */

#ifndef CONFIG_H
#define CONFIG_H

#include <stdint.h>

#ifdef ARDUINO
#include <Arduino.h>
#else
// Stubs for editor/linter when not compiling in Arduino IDE
#define A0 14
#define A1 15
#define A2 16
#endif

// ============================================================================
//  EMG Configuration
// ============================================================================
#ifdef ARDUINO_ARCH_ESP32
  #define EMG_CHANNEL_COUNT 2
  static const uint8_t EMG_PINS[EMG_CHANNEL_COUNT] = {34, 35}; // ESP32 Analog pins
  #define ANALOG_RESOLUTION 4095.0f
#else
  #define EMG_CHANNEL_COUNT 2
  static const uint8_t EMG_PINS[EMG_CHANNEL_COUNT] = {A1, A0}; // Arduino UNO pins
  #define ANALOG_RESOLUTION 1023.0f
#endif

// Sampling rate per channel (Hz)
#define EMG_SAMPLE_RATE_HZ 100

// Moving-average window for envelope extraction
#define EMG_ENVELOPE_WINDOW 128

// ============================================================================
//  Servo Configuration  (Arduino UNO — Robotic Hand)
// ============================================================================
// 6 DOF servo pin assignments — Arduino UNO PWM pins: 3, 5, 6, 9, 10, 11
#define SERVO_PIN_BASE_LR 3    // Servo 1: Base left-right rotation
#define SERVO_PIN_BASE_UD 5    // Servo 2: Base up-down tilt
#define SERVO_PIN_ELBOW_UD 6   // Servo 3: Elbow up-down
#define SERVO_PIN_WRIST_UD 9   // Servo 4: Wrist up-down
#define SERVO_PIN_WRIST_ROT 10 // Servo 5: Wrist rotation
#define SERVO_PIN_CLAMP 11     // Servo 6: Clamp open-close

#define SERVO_COUNT 6

// Servo angle limits (degrees) — tweak per your mechanical build
//                             { BASE_LR,  BASE_UD,  ELBOW_UD,  WRIST_UD,
//                             WRIST_ROT,  CLAMP }
static const int SERVO_MIN[SERVO_COUNT] = {0, 30, 0, 0, 0, 0};
static const int SERVO_MAX[SERVO_COUNT] = {180, 150, 180, 180, 180, 90};
static const int SERVO_HOME[SERVO_COUNT] = {90, 90, 90, 90, 90, 45};

static const int SERVO_PINS[SERVO_COUNT] = {
    SERVO_PIN_BASE_LR,  SERVO_PIN_BASE_UD,   SERVO_PIN_ELBOW_UD,
    SERVO_PIN_WRIST_UD, SERVO_PIN_WRIST_ROT, SERVO_PIN_CLAMP};

// Motion smoothing — max degrees the servo can move per update cycle
#define SERVO_MAX_STEP_DEG 3

// Watchdog — if no command for this many ms, return to home position
#define WATCHDOG_TIMEOUT_MS 2000

// ============================================================================
//  Serial Protocol Packet
// ============================================================================
// Sent from laptop -> Arduino UNO at ~50 Hz
typedef struct __attribute__((packed)) {
  uint8_t header;              // 0xA5 magic byte
  uint8_t angles[SERVO_COUNT]; // Target angles (0-180)
  uint16_t
      emg_raw[EMG_CHANNEL_COUNT]; // Downsampled raw EMG (for debug/logging)
  uint8_t checksum;               // XOR of all preceding bytes
} HandCommand;

#define HAND_CMD_HEADER 0xA5

// ============================================================================
//  MPU6050 Wearable Mouse Configuration  (NEW)
// ============================================================================
#define MPU6050_ENABLED true // Set to false to disable MPU features

// I2C Address (0x68 if AD0 grounded, 0x69 if AD0 pulled high)
#define MPU6050_ADDR 0x68

// Sensitivity settings
#define MPU_GYRO_RANGE 0  // 0=±250°/s, 1=±500°/s, 2=±1000°/s, 3=±2000°/s
#define MPU_ACCEL_RANGE 0 // 0=±2g, 1=±4g, 2=±8g, 3=±16g

// Mouse movement scaling (tune for comfort)
#define MOUSE_SENSITIVITY_X 2.5f // Roll (left/right tilt) -> cursor X
#define MOUSE_SENSITIVITY_Y 2.5f // Pitch (forward/back tilt) -> cursor Y

// Deadzone to prevent drift when hand is still (degrees/second)
#define GYRO_DEADZONE 5.0f

// Surface detection threshold (raw accel Z deviation from calibrated flat)
// When |accelZ - offset| < this value, hand is considered "on surface"
#define SURFACE_THRESHOLD 1500 // Tune based on your mounting orientation

// Calibration samples (keep flat and still during startup)
#define MPU_CALIBRATION_SAMPLES 100
#define MPU_CALIBRATION_DELAY_MS 20 // 100 samples × 20ms = 2 seconds total

// Output format: If true, append MPU data to existing CSV output
#define MPU_STREAM_CONTINUOUS true

// ============================================================================
//  Serial
// ============================================================================
// Serial baud for debug output / Arduino UNO communication
#define SERIAL_BAUD 115200

#endif // CONFIG_H
