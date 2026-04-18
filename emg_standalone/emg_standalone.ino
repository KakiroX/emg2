/*
 * emg_standalone.ino
 * ===================
 * Updated Arduino UNO sketch:
 * 1. 2-Channel EMG Acquisition (A0, A1)
 * 2. IMU Sliding Mouse Tracker (Washout Filter + Gyro Muting)
 */

#include "config.h"
#include <Wire.h>
#include <math.h>

// ============== TYPE DEFINITIONS ==============

struct EMGFilterState {
  float z1_1, z2_1;
  float z1_2, z2_2;
  float z1_3, z2_3;
  float z1_4, z2_4;
};

struct EMGChannel {
  uint8_t pin;
  int circular_buffer[EMG_ENVELOPE_WINDOW];
  int data_index;
  long sum;
  EMGFilterState filter_state;
};

struct MPUData {
  int16_t ax, ay, az;
  int16_t gx, gy, gz;
};

// ============== GLOBAL VARIABLES ==============

EMGChannel emg_channels[EMG_CHANNEL_COUNT];

float vx = 0, vy = 0;
float last_ax = 0, last_ay = 0;
float hpf_ax = 0, hpf_ay = 0;

// ============== IMU SETUP ==============

void setup_mpu6050() {
  Wire.begin();
  Wire.setClock(400000); 

  // Wake up MPU6050
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B); 
  Wire.write(0x00); 
  Wire.endTransmission(true);

  // Set accel range to ±2g (most sensitive for translation)
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x1C); 
  Wire.write(0x00); 
  Wire.endTransmission(true);

  // Set gyro range to ±250 deg/s
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x1B); 
  Wire.write(0x00); 
  Wire.endTransmission(true);
}

MPUData read_mpu6050() {
  MPUData data = {0, 0, 0, 0, 0, 0};
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, 14, true);

  if (Wire.available() >= 14) {
    data.ax = (Wire.read() << 8) | Wire.read();
    data.ay = (Wire.read() << 8) | Wire.read();
    data.az = (Wire.read() << 8) | Wire.read();
    Wire.read(); Wire.read(); // Skip temp
    data.gx = (Wire.read() << 8) | Wire.read();
    data.gy = (Wire.read() << 8) | Wire.read();
    data.gz = (Wire.read() << 8) | Wire.read();
  }
  return data;
}

// ============== EMG FUNCTIONS ==============

void setup_emg_channels() {
  for (int i = 0; i < EMG_CHANNEL_COUNT; i++) {
    emg_channels[i].pin = EMG_PINS[i];
    emg_channels[i].data_index = 0;
    emg_channels[i].sum = 0;
    for (int j = 0; j < EMG_ENVELOPE_WINDOW; j++) emg_channels[i].circular_buffer[j] = 0;
    emg_channels[i].filter_state = {0,0,0,0,0,0,0,0};
  }
}

float apply_filter(float input, EMGFilterState *state) {
  float output = input;
  float x;
  x = output - 0.05159732 * state->z1_1 - 0.36347401 * state->z2_1;
  output = 0.01856301 * x + 0.03712602 * state->z1_1 + 0.01856301 * state->z2_1;
  state->z2_1 = state->z1_1; state->z1_1 = x;
  x = output - (-0.53945795) * state->z1_2 - 0.39764934 * state->z2_2;
  output = 1.00000000 * x + (-2.00000000) * state->z1_2 + 1.00000000 * state->z2_2;
  state->z2_2 = state->z1_2; state->z1_2 = x;
  x = output - 0.47319594 * state->z1_3 - 0.70744137 * state->z2_3;
  output = 1.00000000 * x + 2.00000000 * state->z1_3 + 1.00000000 * state->z2_3;
  state->z2_3 = state->z1_3; state->z1_3 = x;
  x = output - (-1.00211112) * state->z1_4 - 0.74520226 * state->z2_4;
  output = 1.00000000 * x + (-2.00000000) * state->z1_4 + 1.00000000 * state->z2_4;
  state->z2_4 = state->z1_4; state->z1_4 = x;
  return output;
}

int get_envelope(int abs_emg, EMGChannel *ch) {
  ch->sum -= ch->circular_buffer[ch->data_index];
  ch->sum += abs_emg;
  ch->circular_buffer[ch->data_index] = abs_emg;
  ch->data_index = (ch->data_index + 1) % EMG_ENVELOPE_WINDOW;
  return (ch->sum / EMG_ENVELOPE_WINDOW) * 2;
}

// ============== MAIN ==============

void setup() {
  Serial.begin(SERIAL_BAUD);
  setup_emg_channels();
  setup_mpu6050();
  
  // Initialize filter state
  MPUData mpu = read_mpu6050();
  last_ax = mpu.ax / 16384.0;
  last_ay = mpu.ay / 16384.0;
}

void loop() {
  unsigned long present = micros();
  static unsigned long past = 0;
  static long timer = 0;
  timer -= (present - past);
  past = present;

  // Exact 150Hz Tick Loop
  if (timer < 0) {
    float dt = 1.0 / EMG_SAMPLE_RATE_HZ; // 0.00666s
    timer += 1000000 / EMG_SAMPLE_RATE_HZ;

    // A. Read EMG
    for (int i = 0; i < EMG_CHANNEL_COUNT; i++) {
      int sensor_value = analogRead(emg_channels[i].pin);
      int signal = (int)apply_filter(sensor_value, &emg_channels[i].filter_state);
      int env = get_envelope(abs(signal), &emg_channels[i]);
      
      Serial.print(signal); Serial.print(",");
      Serial.print(env); Serial.print(",");
    }

    // B. Read IMU
    MPUData mpu = read_mpu6050();

    float ax = mpu.ax / 16384.0; // g
    float ay = mpu.ay / 16384.0; // g
    float gx = mpu.gx / 131.0;   // deg/s
    float gy = mpu.gy / 131.0;
    float gz = mpu.gz / 131.0;

    static float base_ax = 0;
    static float base_ay = 0;
    static bool first_run = true;
    if (first_run) {
        base_ax = ax; base_ay = ay;
        first_run = false;
    }

    // Continuously adapt baseline slightly to remove temperature drift
    base_ax = base_ax * 0.999 + ax * 0.001;
    base_ay = base_ay * 0.999 + ay * 0.001;

    // Use raw tilt (acceleration minus baseline) for joystick-like velocity
    float tilt_x = ax - base_ax;
    float tilt_y = ay - base_ay;

    // Deadzone to prevent drifting when resting
    if (abs(tilt_x) < 0.05) tilt_x = 0;
    if (abs(tilt_y) < 0.05) tilt_y = 0;

    // "Up" on user's table maps to positive X tilt here, "Right" maps to positive Y tilt
    vx = tilt_y; 
    vy = tilt_x;

    // Output X/Y Tilt Velocity (multiplying by 10 just to keep the scale nice)
    Serial.print(vx * 10.0, 4); Serial.print(",");
    Serial.print(vy * 10.0, 4);
    Serial.println();
  }
}
