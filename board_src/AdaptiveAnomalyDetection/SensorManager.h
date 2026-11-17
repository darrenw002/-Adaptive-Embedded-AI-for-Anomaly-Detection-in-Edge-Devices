
#ifndef SENSOR_MANAGER_H
#define SENSOR_MANAGER_H

#include <Arduino.h>
#include <Wire.h>
#include "Config.h"

struct SensorSample {
    float ax;
    float ay;
    float az;

    float gx;
    float gy;
    float gz;

    float rpm;
};

class SensorManager {
public:
    SensorManager();

    bool begin();

    bool readMPU(
        float &ax,
        float &ay,
        float &az,
        float &gx,
        float &gy,
        float &gz
    );

    bool readSample(SensorSample &sample);

private:
    static constexpr uint8_t MPU_ADDR = 0x68;

    // Training-reference stationary averages.
    // Units: acceleration m/s^2, angular velocity rad/s.
    static constexpr float TRAINING_AX = 0.34323f;
    static constexpr float TRAINING_AY = -0.58840f;
    static constexpr float TRAINING_AZ = 10.19892f;

    static constexpr float TRAINING_GX = 0.05507f;
    static constexpr float TRAINING_GY = 0.09381f;
    static constexpr float TRAINING_GZ = -0.01265f;

    static constexpr uint16_t CALIBRATION_SAMPLES = 500;

    // Current startup-measured stationary averages.
    float currentBias[6];

    bool initializeMPU();
    // bool calibrateSensor();

    // bool readRawMPU(
    //     float &ax,
    //     float &ay,
    //     float &az,
    //     float &gx,
    //     float &gy,
    //     float &gz
    // );

    bool writeRegister(uint8_t reg, uint8_t value);

    bool readRegisters(
        uint8_t reg,
        uint8_t *buffer,
        uint8_t length
    );

    float readRPM();

    static void IRAM_ATTR hallISR();

    static volatile uint32_t lastHallPulseUs;
    static volatile uint32_t hallPulseIntervalUs;
    static volatile bool hallPulseDetected;
};

#endif
