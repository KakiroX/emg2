/*
 * robotic_hand.ino
 * ================
 * Arduino UNO sketch for controlling 6-DOF robotic hand via Serial commands.
 * Receives HandCommand packets from laptop/bridge.
 */

#include "config.h"
#include <Servo.h>

Servo servos[SERVO_COUNT];
float current_angles[SERVO_COUNT];
unsigned long last_cmd_time = 0;

void setup_servos() {
  for (int i = 0; i < SERVO_COUNT; i++) {
    servos[i].attach(SERVO_PINS[i]);
    current_angles[i] = SERVO_HOME[i];
    servos[i].write(current_angles[i]);
  }
}

void update_servos(uint8_t *target_angles) {
  for (int i = 0; i < SERVO_COUNT; i++) {
    int target = target_angles[i];
    if (target < SERVO_MIN[i]) target = SERVO_MIN[i];
    if (target > SERVO_MAX[i]) target = SERVO_MAX[i];

    float diff = target - current_angles[i];
    if (diff > SERVO_MAX_STEP_DEG) diff = SERVO_MAX_STEP_DEG;
    if (diff < -SERVO_MAX_STEP_DEG) diff = -SERVO_MAX_STEP_DEG;

    current_angles[i] += diff;
    servos[i].write((int)current_angles[i]);
  }
  last_cmd_time = millis();
}

void move_to_home() {
  uint8_t home_angles[SERVO_COUNT];
  for (int i = 0; i < SERVO_COUNT; i++) home_angles[i] = SERVO_HOME[i];
  update_servos(home_angles);
}

void setup() {
  Serial.begin(SERIAL_BAUD);
  setup_servos();
  delay(500);
}

void loop() {
  if (Serial.available() >= sizeof(HandCommand)) {
    if (Serial.read() == HAND_CMD_HEADER) {
      uint8_t buffer[sizeof(HandCommand)];
      buffer[0] = HAND_CMD_HEADER;
      Serial.readBytes(buffer + 1, sizeof(HandCommand) - 1);
      
      uint8_t checksum = 0;
      for (int i = 0; i < sizeof(HandCommand) - 1; i++) checksum ^= buffer[i];
      
      if (checksum == buffer[sizeof(HandCommand) - 1]) {
        HandCommand *cmd = (HandCommand *)buffer;
        update_servos(cmd->angles);
      }
    }
  }

  // Watchdog
  if (millis() - last_cmd_time > WATCHDOG_TIMEOUT_MS) {
    move_to_home();
  }
  
  delay(10); // 100Hz control loop
}
