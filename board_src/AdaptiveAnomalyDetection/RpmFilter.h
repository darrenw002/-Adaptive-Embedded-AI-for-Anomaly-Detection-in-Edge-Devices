
#ifndef RPM_FILTER_H
#define RPM_FILTER_H

#include <Arduino.h>
#include "config.h"

class RpmFilter {
public:
    RpmFilter();

    float update(float rpm);

    void reset();

private:
    float buffer[Config::RPM_FILTER_WINDOW];
    float scratch[Config::RPM_FILTER_WINDOW];

    int count;
    int writeIndex;

    float calculateMedian();
    static float quickSelect(
        float* values,
        int length,
        int target
    );
};

#endif
