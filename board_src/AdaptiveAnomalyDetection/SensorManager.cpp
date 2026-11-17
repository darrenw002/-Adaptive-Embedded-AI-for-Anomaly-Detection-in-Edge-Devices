
#include "SensorManager.h"

// --------------------------------------------------
// Static Hall sensor variables
// --------------------------------------------------

volatile uint32_t SensorManager::lastHallPulseUs = 0;
volatile uint32_t SensorManager::hallPulseIntervalUs = 0;
volatile bool SensorManager::hallPulseDetected = false;

// --------------------------------------------------
// Constructor
// --------------------------------------------------

SensorManager::SensorManager() {
}

// --------------------------------------------------
// Begin sensor manager
// --------------------------------------------------

bool SensorManager::begin() {

    Serial.println();
    Serial.println("Initializing SensorManager...");

    // Initialize I2C.
    Wire.begin(
        Config::MPU_SDA_PIN,
        Config::MPU_SCL_PIN
    );

    Wire.setClock(400000);

    // Initialize MPU-6050.
    if (!initializeMPU()) {
        Serial.println("ERROR: MPU-6050 initialization failed.");
        return false;
    }

    Serial.println("MPU-6050 initialized.");

    // Initialize Hall sensor.
    pinMode(Config::HALL_PIN, INPUT_PULLUP);

    lastHallPulseUs = 0;
    hallPulseIntervalUs = 0;
    hallPulseDetected = false;

    attachInterrupt(
        digitalPinToInterrupt(Config::HALL_PIN),
        hallISR,
        FALLING
    );

    Serial.println("Hall sensor initialized.");

    delay(100);

    Serial.println("SensorManager ready.");

    return true;
}

// --------------------------------------------------
// Initialize MPU-6050
// --------------------------------------------------

bool SensorManager::initializeMPU() {

    // Wake up MPU-6050.
    if (!writeRegister(0x6B, 0x00)) {
        return false;
    }

    delay(100);

    // Match original training firmware configuration.
    // Accelerometer: +/- 2g
    // Gyroscope:     +/- 250 degrees/second
    // DLPF:          disabled
    // Sample divider: 0

    if (!writeRegister(0x1C, 0x00)) return false;
    if (!writeRegister(0x1B, 0x00)) return false;
    if (!writeRegister(0x1A, 0x00)) return false;
    if (!writeRegister(0x19, 0x00)) return false;

    delay(100);

    return true;
}

// --------------------------------------------------
// Write MPU register
// --------------------------------------------------

bool SensorManager::writeRegister(
    uint8_t reg,
    uint8_t value
) {
    Wire.beginTransmission(MPU_ADDR);

    Wire.write(reg);
    Wire.write(value);

    return Wire.endTransmission() == 0;
}

// --------------------------------------------------
// Read MPU registers
// --------------------------------------------------

bool SensorManager::readRegisters(
    uint8_t reg,
    uint8_t *buffer,
    uint8_t length
) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(reg);

    if (Wire.endTransmission(false) != 0) {
        return false;
    }

    uint8_t received = Wire.requestFrom(
        MPU_ADDR,
        length
    );

    if (received != length) {
        return false;
    }

    for (uint8_t i = 0; i < length; i++) {
        if (!Wire.available()) {
            return false;
        }

        buffer[i] = Wire.read();
    }

    return true;
}

// --------------------------------------------------
// Read MPU measurements
//
// Uses fixed training-reference offset.
// No startup calibration or dynamic bias.
// --------------------------------------------------

bool SensorManager::readMPU(
    float &ax,
    float &ay,
    float &az,
    float &gx,
    float &gy,
    float &gz
) {
    uint8_t buffer[14];

    if (!readRegisters(0x3B, buffer, 14)) {
        return false;
    }

    int16_t rawAX =
        (int16_t)((buffer[0] << 8) | buffer[1]);

    int16_t rawAY =
        (int16_t)((buffer[2] << 8) | buffer[3]);

    int16_t rawAZ =
        (int16_t)((buffer[4] << 8) | buffer[5]);

    int16_t rawGX =
        (int16_t)((buffer[8] << 8) | buffer[9]);

    int16_t rawGY =
        (int16_t)((buffer[10] << 8) | buffer[11]);

    int16_t rawGZ =
        (int16_t)((buffer[12] << 8) | buffer[13]);

    // Convert acceleration to m/s^2.
    ax = (rawAX / 16384.0f) * 9.80665f;
    ay = (rawAY / 16384.0f) * 9.80665f;
    az = (rawAZ / 16384.0f) * 9.80665f;

    // Fixed AX training offset.
    constexpr float AX_TRAINING_OFFSET = 0.489188f;
    ax += AX_TRAINING_OFFSET;

    // Convert angular velocity to rad/s.
    // constexpr float DEG_TO_RAD = 0.01745329252f;

    gx = (rawGX / 131.0f) * DEG_TO_RAD;
    gy = (rawGY / 131.0f) * DEG_TO_RAD;
    gz = (rawGZ / 131.0f) * DEG_TO_RAD;

    return true;
}

// --------------------------------------------------
// Read RPM from Hall sensor
// --------------------------------------------------

float SensorManager::readRPM() {

    uint32_t interval;
    uint32_t lastPulse;
    bool detected;

    noInterrupts();

    interval = hallPulseIntervalUs;
    lastPulse = lastHallPulseUs;
    detected = hallPulseDetected;

    interrupts();

    uint32_t now = micros();

    if (!detected) {
        return 0.0f;
    }

    if (
        (uint32_t)(now - lastPulse) >
        Config::RPM_TIMEOUT_US
    ) {
        return 0.0f;
    }

    if (interval == 0) {
        return 0.0f;
    }

    float rpm =
        60000000.0f /
        (
            (float)interval *
            Config::MAGNETS_PER_REVOLUTION
        );

    return rpm;
}

// --------------------------------------------------
// Hall sensor interrupt
// --------------------------------------------------

void IRAM_ATTR SensorManager::hallISR() {

    uint32_t currentTime = micros();

    if (lastHallPulseUs != 0) {

        uint32_t interval =
            currentTime - lastHallPulseUs;

        if (
            interval >=
            Config::MIN_HALL_PULSE_INTERVAL_US
        ) {
            hallPulseIntervalUs = interval;
            hallPulseDetected = true;

            lastHallPulseUs = currentTime;
        }

    } else {
        lastHallPulseUs = currentTime;
    }
}

// --------------------------------------------------
// Read complete sensor sample
// --------------------------------------------------

bool SensorManager::readSample(
    SensorSample &sample
) {
    if (
        !readMPU(
            sample.ax,
            sample.ay,
            sample.az,
            sample.gx,
            sample.gy,
            sample.gz
        )
    ) {
        return false;
    }

    sample.rpm = readRPM();

    return true;
}
