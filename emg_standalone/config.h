/*
 * config.h — Shared configuration for EMG-Controlled Robotic Hand
 *
 * Updated for purely Arduino UNO compatibility.
 */

#ifndef CONFIG_H
#define CONFIG_H

#include <stdint.h>
#include <Arduino.h>

// ============================================================================
//  EMG Configuration (Arduino UNO)
// ============================================================================
// We are now using 2 BioAmp EXG pills directly connected to Arduino UNO
#define EMG_CHANNEL_COUNT  2

static const uint8_t EMG_PINS[EMG_CHANNEL_COUNT] = {A0, A1};

// Sampling rate per channel (Hz)
#define EMG_SAMPLE_RATE_HZ    150

// Moving-average window for envelope extraction
#define EMG_ENVELOPE_WINDOW   128

// ============================================================================
//  IMU Configuration (MPU6050 via Hardware I2C - A4/A5)
// ============================================================================
#define IMU_ENABLED           1
#define MPU_ADDR              0x68

// ============================================================================
//  Servo Configuration  (Arduino UNO — Robotic Hand)
// ============================================================================
// 6 DOF servo pin assignments — Arduino UNO PWM pins: 3, 5, 6, 9, 10, 11
#define SERVO_PIN_BASE_LR     3    // Servo 1: Base left-right rotation
#define SERVO_PIN_BASE_UD     5    // Servo 2: Base up-down tilt
#define SERVO_PIN_ELBOW_UD    6    // Servo 3: Elbow up-down
#define SERVO_PIN_WRIST_UD    9    // Servo 4: Wrist up-down
#define SERVO_PIN_WRIST_ROT   10   // Servo 5: Wrist rotation
#define SERVO_PIN_CLAMP       11   // Servo 6: Clamp open-close

#define SERVO_COUNT           6

// Servo angle limits (degrees) — tweak per your mechanical build
//                             { BASE_LR,  BASE_UD,  ELBOW_UD,  WRIST_UD,  WRIST_ROT,  CLAMP }
static const int SERVO_MIN[SERVO_COUNT] = {    0,       30,        0,         0,          0,       0  };
static const int SERVO_MAX[SERVO_COUNT] = {  180,      150,      180,       180,        180,      90  };
static const int SERVO_HOME[SERVO_COUNT]= {   90,       90,       90,        90,         90,      45  };

static const int SERVO_PINS[SERVO_COUNT] = {
    SERVO_PIN_BASE_LR,
    SERVO_PIN_BASE_UD,
    SERVO_PIN_ELBOW_UD,
    SERVO_PIN_WRIST_UD,
    SERVO_PIN_WRIST_ROT,
    SERVO_PIN_CLAMP
};

// Motion smoothing — max degrees the servo can move per update cycle
#define SERVO_MAX_STEP_DEG    3

// Watchdog — if no command for this many ms, return to home position
#define WATCHDOG_TIMEOUT_MS   2000

// ============================================================================
//  Serial Protocol Packet
// ============================================================================
// Sent from laptop -> Arduino UNO at ~50 Hz
typedef struct __attribute__((packed)) {
    uint8_t  header;                           // 0xA5 magic byte
    uint8_t  angles[SERVO_COUNT];              // Target angles (0-180)
    uint16_t emg_raw[EMG_CHANNEL_COUNT];       // Downsampled raw EMG (for debug/logging)
    uint8_t  checksum;                         // XOR of all preceding bytes
} HandCommand;

#define HAND_CMD_HEADER  0xA5

// Serial baud for debug output / Arduino UNO communication
#define SERIAL_BAUD  115200

#endif // CONFIG_H
