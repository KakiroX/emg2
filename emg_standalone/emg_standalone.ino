#include "config.h"
#include <Wire.h>
#include <math.h> // Required for atan2, sqrt
#include "BluetoothSerial.h"

// Check if Bluetooth is enabled in the configuration
#if !defined(CONFIG_BT_ENABLED) || !defined(CONFIG_BLUEDROID_ENABLED)
#error Bluetooth is not enabled! Please run `make menuconfig` to and enable it
#endif

BluetoothSerial SerialBT;

// Define PI if not already defined
#ifndef PI
#define PI 3.14159265358979323846
#endif

struct MPUData {
  int16_t ax, ay, az;
  int16_t gx, gy, gz;
  float pitch; // degrees
  float roll;  // degrees
  bool onSurface;
};

// ============== EMG SECTION ==============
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

EMGChannel emg_channels[EMG_CHANNEL_COUNT];

void setup_emg_channels() {
  for (int i = 0; i < EMG_CHANNEL_COUNT; i++) {
    emg_channels[i].pin = EMG_PINS[i];
    emg_channels[i].data_index = 0;
    emg_channels[i].sum = 0;

    for (int j = 0; j < EMG_ENVELOPE_WINDOW; j++) {
      emg_channels[i].circular_buffer[j] = 0;
    }

    emg_channels[i].filter_state.z1_1 = 0;
    emg_channels[i].filter_state.z2_1 = 0;
    emg_channels[i].filter_state.z1_2 = 0;
    emg_channels[i].filter_state.z2_2 = 0;
    emg_channels[i].filter_state.z1_3 = 0;
    emg_channels[i].filter_state.z2_3 = 0;
    emg_channels[i].filter_state.z1_4 = 0;
    emg_channels[i].filter_state.z2_4 = 0;
  }
}

// Band-Pass Butterworth IIR digital filter
// Stateful per channel so we can process multiple signals
float apply_filter(float input, EMGFilterState *state) {
  float output = input;
  float x;

  x = output - 0.05159732 * state->z1_1 - 0.36347401 * state->z2_1;
  output = 0.01856301 * x + 0.03712602 * state->z1_1 + 0.01856301 * state->z2_1;
  state->z2_1 = state->z1_1;
  state->z1_1 = x;

  x = output - (-0.53945795) * state->z1_2 - 0.39764934 * state->z2_2;
  output =
      1.00000000 * x + (-2.00000000) * state->z1_2 + 1.00000000 * state->z2_2;
  state->z2_2 = state->z1_2;
  state->z1_2 = x;

  x = output - 0.47319594 * state->z1_3 - 0.70744137 * state->z2_3;
  output = 1.00000000 * x + 2.00000000 * state->z1_3 + 1.00000000 * state->z2_3;
  state->z2_3 = state->z1_3;
  state->z1_3 = x;

  x = output - (-1.00211112) * state->z1_4 - 0.74520226 * state->z2_4;
  output =
      1.00000000 * x + (-2.00000000) * state->z1_4 + 1.00000000 * state->z2_4;
  state->z2_4 = state->z1_4;
  state->z1_4 = x;

  return output;
}

// Envelope detection algorithm
int get_envelope(int abs_emg, EMGChannel *ch) {
  ch->sum -= ch->circular_buffer[ch->data_index];
  ch->sum += abs_emg;
  ch->circular_buffer[ch->data_index] = abs_emg;
  ch->data_index = (ch->data_index + 1) % EMG_ENVELOPE_WINDOW;
  return (ch->sum / EMG_ENVELOPE_WINDOW) * 2;
}

// ============== MPU6050 SECTION ==============
const int MPU_ADDR = 0x68;

// Sensitivity settings
const float GYRO_SENSITIVITY = 131.0;    // LSB per deg/s for ±250°/s range
const float ACCEL_SENSITIVITY = 16384.0; // LSB per g for ±2g range
const float MOUSE_SENSITIVITY = 3.0;     // Cursor movement multiplier

// Calibration offsets (set during setup)
float gyroX_offset = 0, gyroY_offset = 0, gyroZ_offset = 0;
float accelZ_offset = 0;

// Tilt angles (computed, not raw)
float pitch = 0; // Forward/back tilt → Y mouse movement
float roll = 0;  // Left/right tilt → X mouse movement

// Surface detection state
bool onSurface = false;

// Timing for angle calculation
unsigned long lastMPUtime = 0;

void setup_mpu6050() {
  Wire.begin();

  // Wake up MPU6050
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);
  Wire.write(0);
  Wire.endTransmission(true);

  // Set gyro range to ±250°/s (most sensitive)
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x1B);
  Wire.write(0x00);
  Wire.endTransmission(true);

  // Set accel range to ±2g (most sensitive)
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x1C);
  Wire.write(0x00);
  Wire.endTransmission(true);

  // Calibrate: keep flat and still for 2 seconds
  delay(2000);
  calibrate_mpu6050();
}

void calibrate_mpu6050() {
  long sumGx = 0, sumGy = 0, sumGz = 0, sumAz = 0;
  int samples = 100;

  for (int i = 0; i < samples; i++) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(0x3B);
    Wire.endTransmission(false);
    Wire.requestFrom(MPU_ADDR, 14, true);

    Wire.read();
    Wire.read(); // Skip ax
    Wire.read();
    Wire.read(); // Skip ay
    int16_t az = (Wire.read() << 8) | Wire.read();
    Wire.read();
    Wire.read(); // Skip temp
    int16_t gx = (Wire.read() << 8) | Wire.read();
    int16_t gy = (Wire.read() << 8) | Wire.read();
    int16_t gz = (Wire.read() << 8) | Wire.read();

    sumGx += gx;
    sumGy += gy;
    sumGz += gz;
    sumAz += az;
    delay(10);
  }

  gyroX_offset = sumGx / samples;
  gyroY_offset = sumGy / samples;
  gyroZ_offset = sumGz / samples;
  accelZ_offset = sumAz / samples;
}

MPUData read_mpu6050() {
  MPUData data;

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, 14, true);

  data.ax = (Wire.read() << 8) | Wire.read();
  data.ay = (Wire.read() << 8) | Wire.read();
  data.az = (Wire.read() << 8) | Wire.read();
  Wire.read();
  Wire.read(); // Temperature
  data.gx = (Wire.read() << 8) | Wire.read();
  data.gy = (Wire.read() << 8) | Wire.read();
  data.gz = (Wire.read() << 8) | Wire.read();

  // Calibrate
  float calGx = (data.gx - gyroX_offset) / GYRO_SENSITIVITY;
  float calGy = (data.gy - gyroY_offset) / GYRO_SENSITIVITY;
  float calGz = (data.gz - gyroZ_offset) / GYRO_SENSITIVITY;
  float calAz = data.az - accelZ_offset;

  // Compute tilt angles using complementary filter
  unsigned long now = micros();
  float dt = (now - lastMPUtime) / 1000000.0;
  lastMPUtime = now;

  if (dt > 0.01 && dt < 0.1) { // Valid dt range (10ms to 100ms)
    // Accelerometer angles (degrees)
    float accPitch =
        atan2(data.ax, sqrt(data.ay * data.ay + data.az * data.az)) * 180.0 /
        PI;
    float accRoll = atan2(data.ay, data.az) * 180.0 / PI;

    // Gyro integration
    pitch += calGx * dt; // Gyro X axis controls pitch
    roll += calGy * dt;  // Gyro Y axis controls roll

    // Complementary filter (98% gyro, 2% accel for stability)
    pitch = pitch * 0.98 + accPitch * 0.02;
    roll = roll * 0.98 + accRoll * 0.02;
  }

  data.pitch = pitch;
  data.roll = roll;

  // Surface detection: Z near zero (relative to calibrated flat position)
  onSurface = abs((int)calAz) < SURFACE_THRESHOLD;
  data.onSurface = onSurface;

  return data;
}

// ============== SETUP & LOOP ==============

void setup() {
  Serial.begin(SERIAL_BAUD);
  SerialBT.begin("ESP32_EMG_Mouse"); // Bluetooth device name
  setup_emg_channels();
  setup_mpu6050();
  delay(100);

  Serial.println("System Ready. Connect via Bluetooth to 'ESP32_EMG_Mouse'");
}

void loop() {
  static unsigned long past = 0;
  unsigned long present = micros();
  unsigned long interval = present - past;
  past = present;

  static long timer = 0;
  timer -= interval;

  if (timer < 0) {
    timer += 1000000 / EMG_SAMPLE_RATE_HZ;

    // Helper to print to both Serial and Bluetooth
    auto dualPrint = [](auto data, bool newline = false, bool comma = false) {
      if (newline) {
        Serial.println(data);
        SerialBT.println(data);
      } else {
        Serial.print(data);
        SerialBT.print(data);
        if (comma) {
          Serial.print(",");
          SerialBT.print(",");
        }
      }
    };

    // Read EMG channels (2 channels as per your config)
    for (int i = 0; i < EMG_CHANNEL_COUNT; i++) {
      int sensor_value = analogRead(emg_channels[i].pin);
      int signal = apply_filter(sensor_value, &emg_channels[i].filter_state);
      int envelop = get_envelope(abs(signal), &emg_channels[i]);

      dualPrint(signal, false, true);
      dualPrint(envelop, false, (i < EMG_CHANNEL_COUNT - 1));
    }

    // Read MPU6050 (at same rate as EMG for synchronization)
    MPUData mpu = read_mpu6050();

    // Output MPU coordinates (Accel X, Y, Z) and drawing state
    // Note: mouseX and mouseY (angles) are no longer recorded as requested
    dualPrint(",", false, false);
    dualPrint(mpu.ax, false, true);
    dualPrint(mpu.ay, false, true);
    dualPrint(mpu.az, false, true);
    
    // Drawing state: true if z coordinate <= 5, else false
    if (mpu.az <= 5) {
      dualPrint("true", true, false);
    } else {
      dualPrint("false", true, false);
    }
  }
}