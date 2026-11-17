
#ifndef CONFIG_H
#define CONFIG_H

namespace Config {

    // -----------------------------
    // Hardware pins
    // -----------------------------

    constexpr int MPU_SDA_PIN = 21;
    constexpr int MPU_SCL_PIN = 22;
    constexpr int HALL_PIN = 27;

    // -----------------------------
    // Sensor configuration
    // -----------------------------

    constexpr uint32_t BAUD_RATE = 115200;

    constexpr uint32_t SAMPLE_RATE_HZ = 100;
    constexpr uint32_t SAMPLE_INTERVAL_US =
        1000000UL / SAMPLE_RATE_HZ;

    constexpr int MAGNETS_PER_REVOLUTION = 4;

    // Reject Hall edges closer than this.
    constexpr uint32_t MIN_HALL_PULSE_INTERVAL_US = 10000;

    // Consider RPM stale after 2 seconds without a pulse.
    constexpr uint32_t RPM_TIMEOUT_US = 2000000;

    // -----------------------------
    // Feature extraction
    // -----------------------------

    constexpr int WINDOW_SIZE = 200;
    constexpr int SEGMENT_COUNT = 4;
    constexpr int SAMPLES_PER_SEGMENT =
        WINDOW_SIZE / SEGMENT_COUNT;

    constexpr int FEATURES_PER_SIGNAL = 4;
    constexpr int SIGNAL_COUNT = 7;

    constexpr int FEATURE_COUNT =
        SEGMENT_COUNT *
        SIGNAL_COUNT *
        FEATURES_PER_SIGNAL;

    // 50% overlap: generate a new window every 100 samples.
    constexpr int WINDOW_STRIDE = 100;

    // -----------------------------
    // RPM filtering
    // -----------------------------

    constexpr int RPM_FILTER_WINDOW = 401;

    // -----------------------------
    // Adaptive normalization
    // -----------------------------

    // EMA update rate. Smaller values adapt more slowly.
    constexpr float ADAPTATION_ALPHA = 0.3f;

    // Only update statistics when the original model considers
    // the window normal.
    constexpr float ADAPTATION_GATE_MULTIPLIER = 3.0f;

    // Limit adaptive standard deviation relative to training std.
    constexpr float MIN_STD_RATIO = 0.5f;
    constexpr float MAX_STD_RATIO = 2.0f;

    // Start with adaptation disabled for baseline testing.
    //constexpr bool ENABLE_ADAPTATION = false;
}

#endif
