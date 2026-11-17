
#include "FeatureExtractor.h"

#include <math.h>

// Feature layout:
// 4 segments
// 7 signals per segment: ax, ay, az, gx, gy, gz, rpm
// 4 features per signal: mean, std, RMS, peak-to-peak
//
// Total: 4 * 7 * 4 = 112 features.

static_assert(
    Config::SEGMENT_COUNT * Config::SAMPLES_PER_SEGMENT
        == Config::WINDOW_SIZE,
    "Segment configuration must exactly fill the window."
);

static_assert(
    Config::SEGMENT_COUNT *
    Config::SIGNAL_COUNT * 4
        == Config::FEATURE_COUNT,
    "Feature count does not match the configured layout."
);

// --------------------------------------------------
// Constructor
// --------------------------------------------------

FeatureExtractor::FeatureExtractor()
    : writeIndex(0),
      samplesCollected(0),
      samplesSinceWindow(0),
      firstWindowGenerated(false) {
}

// --------------------------------------------------
// Reset feature extraction state
// --------------------------------------------------

void FeatureExtractor::reset() {
    writeIndex = 0;
    samplesCollected = 0;
    samplesSinceWindow = 0;
    firstWindowGenerated = false;
}

// --------------------------------------------------
// Add a sensor sample
// --------------------------------------------------

bool FeatureExtractor::addSample(
    const SensorSample& sample,
    float features[Config::FEATURE_COUNT]
) {
    // Store the newest sample.
    samples[writeIndex] = sample;

    // Advance circular buffer.
    writeIndex++;

    if (writeIndex >= Config::WINDOW_SIZE) {
        writeIndex = 0;
    }

    // Track how many samples have been collected.
    if (samplesCollected < Config::WINDOW_SIZE) {
        samplesCollected++;
    }

    // Wait until the first complete window is available.
    if (samplesCollected < Config::WINDOW_SIZE) {
        return false;
    }

    // Generate the first feature vector immediately.
    if (!firstWindowGenerated) {
        firstWindowGenerated = true;
        samplesSinceWindow = 0;
    } else {
        // Generate subsequent windows every WINDOW_STRIDE samples.
        samplesSinceWindow++;

        if (samplesSinceWindow < Config::WINDOW_STRIDE) {
            return false;
        }

        samplesSinceWindow = 0;
    }

    extractFeatures(features);

    return true;
}

// --------------------------------------------------
// Get a sample in chronological order.
//
// Index 0 = oldest sample.
// Index WINDOW_SIZE - 1 = newest sample.
// --------------------------------------------------

const SensorSample& FeatureExtractor::getChronologicalSample(
    int chronologicalIndex
) const {
    int bufferIndex =
        (writeIndex + chronologicalIndex) %
        Config::WINDOW_SIZE;

    return samples[bufferIndex];
}

// --------------------------------------------------
// Get signal value from a sensor sample.
//
// Signal ordering must match Python:
// 0 ax
// 1 ay
// 2 az
// 3 gx
// 4 gy
// 5 gz
// 6 rpm
// --------------------------------------------------

float FeatureExtractor::getSignalValue(
    const SensorSample& sample,
    int signal
) const {
    switch (signal) {
        case 0: return sample.ax;
        case 1: return sample.ay;
        case 2: return sample.az;
        case 3: return sample.gx;
        case 4: return sample.gy;
        case 5: return sample.gz;
        case 6: return sample.rpm;

        default: return 0.0f;
    }
}

// --------------------------------------------------
// Calculate four features for one segment and signal.
//
// Population standard deviation is used (ddof=0).
// --------------------------------------------------

void FeatureExtractor::calculateSegmentFeatures(
    int segment,
    int signal,
    float& mean,
    float& stdDev,
    float& rms,
    float& peakToPeak
) const {
    const int segmentStart =
        segment * Config::SAMPLES_PER_SEGMENT;

    const int segmentLength =
        Config::SAMPLES_PER_SEGMENT;

    float sum = 0.0f;
    float sumSquares = 0.0f;

    float minimum = INFINITY;
    float maximum = -INFINITY;

    // First pass: mean, RMS, minimum, maximum.
    for (int i = 0; i < segmentLength; i++) {
        const int chronologicalIndex =
            segmentStart + i;

        const SensorSample& sample =
            getChronologicalSample(chronologicalIndex);

        const float value =
            getSignalValue(sample, signal);

        sum += value;
        sumSquares += value * value;

        if (value < minimum) {
            minimum = value;
        }

        if (value > maximum) {
            maximum = value;
        }
    }

    const float n = (float)segmentLength;

    mean = sum / n;

    rms = sqrtf(sumSquares / n);

    peakToPeak = maximum - minimum;

    // Second pass: population variance.
    float variance = 0.0f;

    for (int i = 0; i < segmentLength; i++) {
        const int chronologicalIndex =
            segmentStart + i;

        const SensorSample& sample =
            getChronologicalSample(chronologicalIndex);

        const float value =
            getSignalValue(sample, signal);

        const float difference =
            value - mean;

        variance += difference * difference;
    }

    variance /= n;

    stdDev = sqrtf(variance);
}

// --------------------------------------------------
// Extract all features.
//
// Ordering:
// Segment 1:
//   ax_mean, ax_std, ax_rms, ax_p2p
//   ay_mean, ay_std, ay_rms, ay_p2p
//   ...
//   rpm_mean, rpm_std, rpm_rms, rpm_p2p
//
// Then repeat for segments 2, 3, and 4.
// --------------------------------------------------

void FeatureExtractor::extractFeatures(
    float features[Config::FEATURE_COUNT]
) {
    int featureIndex = 0;

    for (int segment = 0;
         segment < Config::SEGMENT_COUNT;
         segment++) {

        for (int signal = 0;
             signal < Config::SIGNAL_COUNT;
             signal++) {

            float mean = 0.0f;
            float stdDev = 0.0f;
            float rms = 0.0f;
            float peakToPeak = 0.0f;

            calculateSegmentFeatures(
                segment,
                signal,
                mean,
                stdDev,
                rms,
                peakToPeak
            );

            features[featureIndex++] = mean;
            features[featureIndex++] = stdDev;
            features[featureIndex++] = rms;
            features[featureIndex++] = peakToPeak;
        }
    }

    // Ensure the expected number of features was generated.
    // The static_assert above checks the configuration at compile time.
}

// --------------------------------------------------
// Print AX feature summaries.
//
// AX occupies the first four features of each
// 28-feature segment.
// --------------------------------------------------

void FeatureExtractor::printRawWindowCSV() const {
    Serial.println(
        "sample,ax,ay,az,gx,gy,gz,rpm"
    );

    for (int i = 0; i < Config::WINDOW_SIZE; i++) {
        const SensorSample& sample =
            getChronologicalSample(i);

        Serial.printf(
            "%d,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.5f\n",
            i,
            sample.ax,
            sample.ay,
            sample.az,
            sample.gx,
            sample.gy,
            sample.gz,
            sample.rpm
        );
    }
}
