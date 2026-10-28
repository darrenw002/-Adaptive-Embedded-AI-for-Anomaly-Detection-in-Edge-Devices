
#include <Wire.h>

// --------------------------------------------------
// Configuration
// --------------------------------------------------

#define HALL_PIN 27
#define SDA_PIN 21
#define SCL_PIN 22

#define MPU_ADDR 0x68

constexpr uint32_t SAMPLE_INTERVAL_US = 10000; // 100 Hz
constexpr uint8_t MAGNETS_PER_REV = 4;

// Default MPU6050 ranges:
// Accelerometer: +/- 2g
// Gyroscope: +/- 250 degrees/second

constexpr float ACCEL_SCALE = 16384.0f;
constexpr float GYRO_SCALE = 131.0f;

// Hall sensor variables
volatile uint32_t pulseCount = 0;
volatile uint32_t lastPulseUs = 0;
volatile uint32_t pulseIntervalUs = 0;


// --------------------------------------------------
// MPU6050 Initialization
// --------------------------------------------------

bool initializeMPU() {

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);
  Wire.write(0x00);  // Wake up MPU6050

  byte error = Wire.endTransmission();

  if (error != 0) {
    return false;
  }

  delay(100);

  Serial.println("MPU6050 initialized!");

  return true;
}


// --------------------------------------------------
// Read MPU6050
// --------------------------------------------------

bool readMPU(
  float &ax, float &ay, float &az,
  float &gx, float &gy, float &gz
) {

  // Start reading at accelerometer X register
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);

  byte error = Wire.endTransmission(false);

  if (error != 0) {
    return false;
  }

  // Read all 14 bytes in one transaction
  if (Wire.requestFrom(MPU_ADDR, (uint8_t)14, (uint8_t)true) != 14) {
    while (Wire.available()) {
      Wire.read();
    }
    return false;
  }

  // Accelerometer
  int16_t rawAX = (Wire.read() << 8) | Wire.read();
  int16_t rawAY = (Wire.read() << 8) | Wire.read();
  int16_t rawAZ = (Wire.read() << 8) | Wire.read();

  // Skip temperature
  Wire.read();
  Wire.read();

  // Gyroscope
  int16_t rawGX = (Wire.read() << 8) | Wire.read();
  int16_t rawGY = (Wire.read() << 8) | Wire.read();
  int16_t rawGZ = (Wire.read() << 8) | Wire.read();

  // Convert acceleration to m/s^2
  ax = (rawAX / ACCEL_SCALE) * 9.80665f;
  ay = (rawAY / ACCEL_SCALE) * 9.80665f;
  az = (rawAZ / ACCEL_SCALE) * 9.80665f;

  // Convert gyroscope to rad/s
  gx = (rawGX / GYRO_SCALE) * (PI / 180.0f);
  gy = (rawGY / GYRO_SCALE) * (PI / 180.0f);
  gz = (rawGZ / GYRO_SCALE) * (PI / 180.0f);

  return true;
}


// --------------------------------------------------
// Hall Sensor Interrupt
// --------------------------------------------------

void ARDUINO_ISR_ATTR hallISR() {

  uint32_t now = micros();

  // Reject glitches shorter than 1000 us
  if (lastPulseUs != 0 &&
      now - lastPulseUs < 1000) {
    return;
  }

  if (lastPulseUs != 0) {
    pulseIntervalUs = now - lastPulseUs;
  }

  lastPulseUs = now;
  pulseCount++;
}


// --------------------------------------------------
// Setup
// --------------------------------------------------

void setup() {

  Serial.begin(115200);

  // Hall sensor
  pinMode(HALL_PIN, INPUT_PULLUP);

  attachInterrupt(
    digitalPinToInterrupt(HALL_PIN),
    hallISR,
    FALLING
  );

  // MPU6050
  Wire.begin(SDA_PIN, SCL_PIN);

  Serial.println("\n=== Sensor Initialization ===");

  if (!initializeMPU()) {
    Serial.println("ERROR: MPU6050 not detected!");

    while (true) {
      delay(100);
    }
  }

  // CSV header
  Serial.println(
    "time_us,ax,ay,az,gx,gy,gz,pulses,rpm"
  );
}


// --------------------------------------------------
// Main Sampling Loop
// --------------------------------------------------

void loop() {

  static uint32_t nextSampleUs = micros();
  static uint32_t previousCount = 0;

  uint32_t now = micros();

  // Maintain 100 Hz sampling
  if ((int32_t)(now - nextSampleUs) < 0) {
    return;
  }

  nextSampleUs += SAMPLE_INTERVAL_US;

  // Copy Hall sensor values safely
  uint32_t count;
  uint32_t interval;
  uint32_t lastPulse;

  noInterrupts();

  count = pulseCount;
  interval = pulseIntervalUs;
  lastPulse = lastPulseUs;

  interrupts();

  // Read accelerometer and gyroscope
  float ax, ay, az, gx, gy, gz;

  if (!readMPU(ax, ay, az, gx, gy, gz)) {
    return;
  }

  // Calculate RPM using four magnets per revolution
  float rpm = 0.0f;

  uint32_t currentUs = micros();

  if (lastPulse != 0 &&
      currentUs - lastPulse < 2000000UL &&
      interval > 0) {

    rpm = 60000000.0f /
          ((float)interval * MAGNETS_PER_REV);
  }

  // Output CSV data
  Serial.print(now);
  Serial.print(",");

  Serial.print(ax, 4);
  Serial.print(",");
  Serial.print(ay, 4);
  Serial.print(",");
  Serial.print(az, 4);
  Serial.print(",");

  Serial.print(gx, 4);
  Serial.print(",");
  Serial.print(gy, 4);
  Serial.print(",");
  Serial.print(gz, 4);
  Serial.print(",");

  Serial.print(count - previousCount);
  Serial.print(",");

  Serial.println(rpm, 2);

  previousCount = count;
}
