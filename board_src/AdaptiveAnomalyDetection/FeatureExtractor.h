
#ifndef FEATURE_EXTRACTOR_H
#define FEATURE_EXTRACTOR_H

#include <Arduino.h>
#include "SensorManager.h"
#include "config.h"

class FeatureExtractor {
public:
    FeatureExtractor();

    // Returns true when a complete feature vector is available.
    bool addSample(
        const SensorSample& sample,
        float features[Config::FEATURE_COUNT]
    );

    void reset();

    // Prints the current 200-sample window in chronological CSV order.
    // Call only when a complete window is available.
    void printRawWindowCSV() const;

private:
    SensorSample samples[Config::WINDOW_SIZE];

    // Points to the oldest sample once the buffer is full.
    // Before the buffer is full, points to the next free position.
    int writeIndex;

    int samplesCollected;
    int samplesSinceWindow;
    bool firstWindowGenerated;

    void extractFeatures(
        float features[Config::FEATURE_COUNT]
    );

    void calculateSegmentFeatures(
        int segment,
        int signal,
        float& mean,
        float& stdDev,
        float& rms,
        float& peakToPeak
    ) const;

    float getSignalValue(
        const SensorSample& sample,
        int signal
    ) const;

    const SensorSample& getChronologicalSample(
        int chronologicalIndex
    ) const;
};

#endif
