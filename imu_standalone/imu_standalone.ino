/*
 * imu_standalone.ino
 * ==================
 * Standalone Arduino UNO sketch for MPU6050 acquisition.
 */

#include "config.h"
#include <Wire.h>

struct MPUData {
  int16_t ax, ay, az;
  int16_t gx, gy, gz;
};

void setup_mpu6050() {
  Wire.begin();
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B); 
  Wire.write(0);    
  Wire.endTransmission(true);
  Serial.println("MPU6050 Initialized");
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

void setup() {
  Serial.begin(SERIAL_BAUD);
  setup_mpu6050();
}

void loop() {
  MPUData mpu = read_mpu6050();

  // Format: AccelX,AccelY,AccelZ,GyroX,GyroY,GyroZ
  Serial.print(mpu.ax); Serial.print(",");
  Serial.print(mpu.ay); Serial.print(",");
  Serial.print(mpu.az); Serial.print(",");
  Serial.print(mpu.gx); Serial.print(",");
  Serial.print(mpu.gy); Serial.print(",");
  Serial.println(mpu.gz);

  delay(20); 
}
