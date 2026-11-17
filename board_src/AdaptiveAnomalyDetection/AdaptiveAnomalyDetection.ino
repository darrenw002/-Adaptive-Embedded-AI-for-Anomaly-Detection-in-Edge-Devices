
#include <Arduino.h>
#include <math.h>

#include "config.h"
#include "ModelWeights.h"
#include "SensorManager.h"
#include "RpmFilter.h"
#include "FeatureExtractor.h"
#include "Autoencoder.h"
#include "AdaptiveModule.h"

// --------------------------------------------------
// Module instances
// --------------------------------------------------

SensorManager sensorManager;
RpmFilter rpmFilter;
FeatureExtractor featureExtractor;
Autoencoder autoencoder;
AdaptiveModule adaptiveModule;

// --------------------------------------------------
// Buffers
// --------------------------------------------------

SensorSample currentSample;

float features[Config::FEATURE_COUNT];
float adaptedFeatures[Config::FEATURE_COUNT];

// --------------------------------------------------
// Timing
// --------------------------------------------------

uint32_t nextSampleTimeUs = 0;

// --------------------------------------------------
// Baseline collection
// --------------------------------------------------

const uint32_t BASELINE_WINDOWS = 50;

bool baselineCollecting = false;
bool baselineCollectionRequested = false;

uint32_t baselineWindowCount = 0;

float collectedMean[Config::FEATURE_COUNT];
float collectedM2[Config::FEATURE_COUNT];
float collectedVariance[Config::FEATURE_COUNT];

// --------------------------------------------------
// BOOT button
// --------------------------------------------------

#define BASELINE_BUTTON_PIN 0

bool lastButtonReading = HIGH;
bool stableButtonState = HIGH;

uint32_t lastDebounceTime = 0;

const uint32_t DEBOUNCE_DELAY_MS = 50;

// --------------------------------------------------
// Diagnostics
// --------------------------------------------------

uint32_t diagnosticWindowCounter = 0;

const uint32_t DIAGNOSTIC_INTERVAL = 10;

// --------------------------------------------------
// Button handler
// --------------------------------------------------

void handleBaselineButton() {

    bool currentReading =
        digitalRead(BASELINE_BUTTON_PIN);

    if (currentReading != lastButtonReading) {

        lastDebounceTime = millis();

        lastButtonReading = currentReading;
    }

    if (millis() - lastDebounceTime >= DEBOUNCE_DELAY_MS) {

        if (currentReading != stableButtonState) {

            stableButtonState = currentReading;

            // Active LOW: button pressed
            if (stableButtonState == LOW) {

                if (!baselineCollecting) {

                    baselineCollectionRequested = true;

                } else {

                    Serial.println(
                        "Baseline collection already in progress."
                    );
                }
            }
        }
    }
}

// --------------------------------------------------
// Start baseline collection
// --------------------------------------------------

void startBaselineCollection() {

    baselineCollecting = true;
    baselineWindowCount = 0;

    for (int i = 0; i < Config::FEATURE_COUNT; i++) {

        collectedMean[i] = 0.0f;
        collectedM2[i] = 0.0f;
        collectedVariance[i] = 0.0f;
    }

    Serial.println();
    Serial.println("================================");
    Serial.println("NEW BASELINE COLLECTION STARTED");
    Serial.println("================================");

    Serial.println("Collecting 50 feature windows...");
    Serial.println("Keep the motor at a stable RPM.");
}

// --------------------------------------------------
// Collect one baseline window
// --------------------------------------------------

void collectBaselineWindow() {

    // Validate all features before updating statistics.
    for (int i = 0; i < Config::FEATURE_COUNT; i++) {

        if (!isfinite(features[i])) {

            Serial.println(
                "Invalid feature detected. Window discarded."
            );

            return;
        }
    }

    baselineWindowCount++;

    // Welford's online mean and variance algorithm.
    for (int i = 0; i < Config::FEATURE_COUNT; i++) {

        float value = features[i];

        float delta =
            value - collectedMean[i];

        collectedMean[i] +=
            delta / baselineWindowCount;

        float delta2 =
            value - collectedMean[i];

        collectedM2[i] +=
            delta * delta2;
    }

    Serial.print("Baseline progress: ");

    Serial.print(baselineWindowCount);
    Serial.print(" / ");
    Serial.println(BASELINE_WINDOWS);

    // Finish collection.
    if (baselineWindowCount >= BASELINE_WINDOWS) {

        for (int i = 0; i < Config::FEATURE_COUNT; i++) {

            // Sample variance (N - 1).
            collectedVariance[i] =
                collectedM2[i] / (BASELINE_WINDOWS - 1);
        }

        // Install the new baseline.
        adaptiveModule.setStatistics(
            collectedMean,
            collectedVariance
        );

        baselineCollecting = false;

        diagnosticWindowCounter = 0;

        Serial.println();
        Serial.println("================================");
        Serial.println("NEW BASELINE INSTALLED");
        Serial.println("================================");

        Serial.println("Normal inference resumed.");
    }
}

// --------------------------------------------------
// Original normalization diagnostics
// --------------------------------------------------

void printNormalizationSummary() {

    float minValue = INFINITY;
    float maxValue = -INFINITY;
    float sumSquares = 0.0f;

    for (int i = 0; i < Config::FEATURE_COUNT; i++) {

        float value =
            (features[i] -
             ModelWeights::NORMALIZATION_MEAN[i]) /
            ModelWeights::NORMALIZATION_STD[i];

        minValue = min(minValue, value);
        maxValue = max(maxValue, value);

        sumSquares += value * value;
    }

    Serial.println("\n===== ORIGINAL NORMALIZATION =====");

    Serial.print("Minimum: ");
    Serial.println(minValue, 6);

    Serial.print("Maximum: ");
    Serial.println(maxValue, 6);

    Serial.print("Mean squared magnitude: ");

    Serial.println(
        sumSquares / Config::FEATURE_COUNT,
        6
    );
}

// --------------------------------------------------
// Adapted normalization diagnostics
// --------------------------------------------------

void printAdaptedNormalizationSummary() {

    float minValue = INFINITY;
    float maxValue = -INFINITY;
    float sumSquares = 0.0f;

    for (int i = 0; i < Config::FEATURE_COUNT; i++) {

        float value =
            (adaptedFeatures[i] -
             ModelWeights::NORMALIZATION_MEAN[i]) /
            ModelWeights::NORMALIZATION_STD[i];

        minValue = min(minValue, value);
        maxValue = max(maxValue, value);

        sumSquares += value * value;
    }

    Serial.println("\n===== ADAPTED NORMALIZATION =====");

    Serial.print("Minimum: ");
    Serial.println(minValue, 6);

    Serial.print("Maximum: ");
    Serial.println(maxValue, 6);

    Serial.print("Mean squared magnitude: ");

    Serial.println(
        sumSquares / Config::FEATURE_COUNT,
        6
    );
}

// --------------------------------------------------
// Setup
// --------------------------------------------------

void setup() {

    Serial.begin(Config::BAUD_RATE);

    pinMode(BASELINE_BUTTON_PIN, INPUT_PULLUP);

    delay(1000);

    Serial.println();
    Serial.println("==============================");
    Serial.println("Adaptive Anomaly Detection");
    Serial.println("==============================");

    if (!sensorManager.begin()) {

        Serial.println("Sensor initialization failed.");

        while (true) {
            delay(1000);
        }
    }

    rpmFilter.reset();

    featureExtractor.reset();

    adaptiveModule.reset();

    baselineCollecting = false;
    baselineCollectionRequested = false;

    nextSampleTimeUs = micros();

    Serial.println("System ready.");
    Serial.println("Using original training baseline.");
    Serial.println("Press BOOT to collect a new baseline.");
}

// --------------------------------------------------
// Main loop
// --------------------------------------------------

void loop() {

    // ----------------------------------------------
    // 0. Check button
    // ----------------------------------------------

    handleBaselineButton();

    // ----------------------------------------------
    // Maintain approximately 100 Hz sampling
    // ----------------------------------------------

    while ((int32_t)(micros() - nextSampleTimeUs) < 0) {

        handleBaselineButton();

        delayMicroseconds(100);
    }

    nextSampleTimeUs += Config::SAMPLE_INTERVAL_US;

    // ----------------------------------------------
    // 1. Read sensors
    // ----------------------------------------------

    if (!sensorManager.readSample(currentSample)) {

        Serial.println("Sensor read failed.");

        return;
    }

    // ----------------------------------------------
    // 2. Filter RPM
    // ----------------------------------------------

    currentSample.rpm =
        rpmFilter.update(currentSample.rpm);

    // ----------------------------------------------
    // 3. Extract features
    // ----------------------------------------------

    bool featuresReady = featureExtractor.addSample(
        currentSample,
        features
    );

    if (!featuresReady) {
        return;
    }

    // ----------------------------------------------
    // 4. Start requested baseline collection
    // ----------------------------------------------

    if (baselineCollectionRequested) {

        baselineCollectionRequested = false;

        startBaselineCollection();
    }

    // ----------------------------------------------
    // 5. Collect new baseline if requested
    // ----------------------------------------------

    if (baselineCollecting) {

        collectBaselineWindow();

        return;
    }

    // ----------------------------------------------
    // 6. Baseline inference
    // ----------------------------------------------

    float baselineError =
        autoencoder.calculateReconstructionError(
            features
        );

    float threshold =
        autoencoder.getThreshold();

    // ----------------------------------------------
    // 7. Transform using current adaptive statistics
    // ----------------------------------------------

    adaptiveModule.transform(
        features,
        adaptedFeatures
    );

    // ----------------------------------------------
    // 8. Final inference
    // ----------------------------------------------

    float finalError =
        autoencoder.calculateReconstructionError(
            adaptedFeatures
        );

    bool anomaly =
        finalError > threshold;

    // ----------------------------------------------
    // 9. Print inference results
    // ----------------------------------------------

    Serial.println();
    Serial.println("---------- INFERENCE ----------");

    Serial.print("Baseline error: ");
    Serial.println(baselineError, 6);

    Serial.print("Final error: ");
    Serial.println(finalError, 6);

    Serial.print("Threshold: ");
    Serial.println(threshold, 6);

    Serial.print("RPM: ");
    Serial.println(currentSample.rpm, 2);

    Serial.print("Result: ");

    if (anomaly) {
        Serial.println("ANOMALY DETECTED");
    } else {
        Serial.println("NORMAL");
    }

    printNormalizationSummary();

    printAdaptedNormalizationSummary();

    Serial.println("-------------------------------");

    // ----------------------------------------------
    // 10. Periodic adaptive diagnostics
    // ----------------------------------------------

    diagnosticWindowCounter++;

    if (diagnosticWindowCounter >= DIAGNOSTIC_INTERVAL) {

        adaptiveModule.printStatistics();

        diagnosticWindowCounter = 0;
    }
}
