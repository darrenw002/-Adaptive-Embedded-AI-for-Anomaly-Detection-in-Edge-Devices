
#ifndef ADAPTIVE_MODULE_H
#define ADAPTIVE_MODULE_H

#include <Arduino.h>
#include "config.h"

class AdaptiveModule {

public:

    AdaptiveModule();

    void initializeStatistics();

    void reset();

    // Transform raw features using adaptive statistics.
    void transform(
        const float input[Config::FEATURE_COUNT],
        float output[Config::FEATURE_COUNT]
    ) const;

    // Update adaptive statistics using an accepted window.
    bool updateIfAccepted(
        const float features[Config::FEATURE_COUNT],
        float reconstructionError,
        float threshold
    );

    // Replace adaptive statistics with newly collected baseline.
    void setStatistics(
        const float means[Config::FEATURE_COUNT],
        const float variances[Config::FEATURE_COUNT]
    );

    // Print adaptive statistics.
    void printStatistics() const;

private:

    float adaptiveMean[Config::FEATURE_COUNT];

    float adaptiveVariance[Config::FEATURE_COUNT];

    uint32_t acceptedWindows;
    uint32_t rejectedWindows;
};

#endif
