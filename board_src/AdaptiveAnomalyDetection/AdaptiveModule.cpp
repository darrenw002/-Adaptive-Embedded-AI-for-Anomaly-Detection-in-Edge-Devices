
#include "AdaptiveModule.h"
#include "ModelWeights.h"
#include <math.h>

// --------------------------------------------------
// Constructor
// --------------------------------------------------

AdaptiveModule::AdaptiveModule() {

    initializeStatistics();
}

// --------------------------------------------------
// Initialize using original training statistics
// --------------------------------------------------

void AdaptiveModule::initializeStatistics() {

    for (int i = 0; i < Config::FEATURE_COUNT; i++) {

        adaptiveMean[i] =
            ModelWeights::NORMALIZATION_MEAN[i];

        float stdDev =
            ModelWeights::NORMALIZATION_STD[i];

        adaptiveVariance[i] =
            stdDev * stdDev;
    }

    acceptedWindows = 0;
    rejectedWindows = 0;
}

// --------------------------------------------------
// Reset
// --------------------------------------------------

void AdaptiveModule::reset() {

    initializeStatistics();
}

// --------------------------------------------------
// Install new baseline statistics
// --------------------------------------------------

void AdaptiveModule::setStatistics(
    const float means[Config::FEATURE_COUNT],
    const float variances[Config::FEATURE_COUNT]
) {

    for (int i = 0; i < Config::FEATURE_COUNT; i++) {

        float trainingStd =
            ModelWeights::NORMALIZATION_STD[i];

        float minStd =
            trainingStd * Config::MIN_STD_RATIO;

        float maxStd =
            trainingStd * Config::MAX_STD_RATIO;

        float minVariance =
            minStd * minStd;

        float maxVariance =
            maxStd * maxStd;

        // Use the newly collected mean.
        adaptiveMean[i] = means[i];

        // Keep variance within configured limits.
        adaptiveVariance[i] = constrain(
            variances[i],
            minVariance,
            maxVariance
        );
    }

    acceptedWindows = 0;
    rejectedWindows = 0;

    Serial.println("New adaptive statistics installed.");
}

// --------------------------------------------------
// Transform features
// --------------------------------------------------

void AdaptiveModule::transform(
    const float input[Config::FEATURE_COUNT],
    float output[Config::FEATURE_COUNT]
) const {

    for (int i = 0; i < Config::FEATURE_COUNT; i++) {

        float trainingMean =
            ModelWeights::NORMALIZATION_MEAN[i];

        float trainingStd =
            ModelWeights::NORMALIZATION_STD[i];

        float adaptiveStd =
            sqrtf(adaptiveVariance[i]);

        // Prevent division by zero and excessive scaling.
        float minStd =
            trainingStd * Config::MIN_STD_RATIO;

        float maxStd =
            trainingStd * Config::MAX_STD_RATIO;

        adaptiveStd = constrain(
            adaptiveStd,
            minStd,
            maxStd
        );

        // Map adaptive-normalized data into original
        // training normalization coordinates.
        output[i] =
            trainingMean +
            (input[i] - adaptiveMean[i]) *
            (trainingStd / adaptiveStd);
    }
}

// --------------------------------------------------
// Update adaptive statistics
// --------------------------------------------------

bool AdaptiveModule::updateIfAccepted(
    const float features[Config::FEATURE_COUNT],
    float reconstructionError,
    float threshold
) {

    if (!isfinite(reconstructionError) ||
        !isfinite(threshold) ||
        threshold <= 0.0f) {

        rejectedWindows++;
        return false;
    }

    float acceptanceLimit =
        threshold * Config::ADAPTATION_GATE_MULTIPLIER;

    if (reconstructionError > acceptanceLimit) {

        rejectedWindows++;
        return false;
    }

    const float alpha =
        Config::ADAPTATION_ALPHA;

    // Validate all features before updating.
    for (int i = 0; i < Config::FEATURE_COUNT; i++) {

        if (!isfinite(features[i])) {

            rejectedWindows++;
            return false;
        }
    }

    // Update mean and variance.
    for (int i = 0; i < Config::FEATURE_COUNT; i++) {

        float oldMean = adaptiveMean[i];

        float difference =
            features[i] - oldMean;

        float newMean =
            oldMean + alpha * difference;

        float newVariance =
            (1.0f - alpha) *
            (
                adaptiveVariance[i] +
                alpha * difference * difference
            );

        float trainingStd =
            ModelWeights::NORMALIZATION_STD[i];

        float minStd =
            trainingStd * Config::MIN_STD_RATIO;

        float maxStd =
            trainingStd * Config::MAX_STD_RATIO;

        float minVariance =
            minStd * minStd;

        float maxVariance =
            maxStd * maxStd;

        newVariance = constrain(
            newVariance,
            minVariance,
            maxVariance
        );

        adaptiveMean[i] = newMean;
        adaptiveVariance[i] = newVariance;
    }

    acceptedWindows++;

    return true;
}

// --------------------------------------------------
// Print adaptive statistics
// --------------------------------------------------

void AdaptiveModule::printStatistics() const {

    Serial.println();
    Serial.println("===== ADAPTIVE STATISTICS =====");

    Serial.print("Accepted windows: ");
    Serial.println(acceptedWindows);

    Serial.print("Rejected windows: ");
    Serial.println(rejectedWindows);

    Serial.print("Acceptance rate: ");

    uint32_t totalWindows =
        acceptedWindows + rejectedWindows;

    if (totalWindows > 0) {

        float acceptanceRate =
            100.0f * acceptedWindows / totalWindows;

        Serial.print(acceptanceRate, 2);
        Serial.println("%");

    } else {

        Serial.println("N/A");
    }

    const int diagnosticFeatures[] = {
        24, 26, 52, 54, 80, 82, 85, 97, 108, 110
    };

    const int diagnosticCount =
        sizeof(diagnosticFeatures) /
        sizeof(diagnosticFeatures[0]);

    for (int j = 0; j < diagnosticCount; j++) {

        int i = diagnosticFeatures[j];

        if (i >= Config::FEATURE_COUNT) {
            continue;
        }

        float trainingMean =
            ModelWeights::NORMALIZATION_MEAN[i];

        float trainingStd =
            ModelWeights::NORMALIZATION_STD[i];

        float adaptiveStd =
            sqrtf(adaptiveVariance[i]);

        Serial.println();

        Serial.print("Feature ");
        Serial.println(i);

        Serial.print("  Training mean: ");
        Serial.println(trainingMean, 6);

        Serial.print("  Adaptive mean: ");
        Serial.println(adaptiveMean[i], 6);

        Serial.print("  Mean displacement: ");
        Serial.println(
            adaptiveMean[i] - trainingMean,
            6
        );

        Serial.print("  Training std: ");
        Serial.println(trainingStd, 6);

        Serial.print("  Adaptive std: ");
        Serial.println(adaptiveStd, 6);

        Serial.print("  Std ratio: ");
        Serial.println(
            adaptiveStd / trainingStd,
            6
        );
    }

    Serial.println("===============================");
}
