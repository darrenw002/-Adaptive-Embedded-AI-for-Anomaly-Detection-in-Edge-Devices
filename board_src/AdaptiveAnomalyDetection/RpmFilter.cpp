
#include "RpmFilter.h"

RpmFilter::RpmFilter()
    : count(0), writeIndex(0) {
    reset();
}

void RpmFilter::reset() {
    count = 0;
    writeIndex = 0;

    for (int i = 0; i < Config::RPM_FILTER_WINDOW; i++) {
        buffer[i] = 0.0f;
        scratch[i] = 0.0f;
    }
}

float RpmFilter::update(float rpm) {
    // Ignore invalid or unavailable RPM measurements.
    if (!isfinite(rpm) || rpm <= 0.0f) {
        return count > 0 ? calculateMedian() : 0.0f;
    }

    buffer[writeIndex] = rpm;

    writeIndex++;
    if (writeIndex >= Config::RPM_FILTER_WINDOW) {
        writeIndex = 0;
    }

    if (count < Config::RPM_FILTER_WINDOW) {
        count++;
    }

    return calculateMedian();
}

float RpmFilter::calculateMedian() {
    if (count == 0) {
        return 0.0f;
    }

    for (int i = 0; i < count; i++) {
        scratch[i] = buffer[i];
    }

    return quickSelect(scratch, count, count / 2);
}

// Quickselect: finds the element at the requested sorted position.
float RpmFilter::quickSelect(
    float* values,
    int length,
    int target
) {
    int left = 0;
    int right = length - 1;

    while (left < right) {
        float pivot = values[right];
        int storeIndex = left;

        for (int i = left; i < right; i++) {
            if (values[i] <= pivot) {
                float temp = values[i];
                values[i] = values[storeIndex];
                values[storeIndex] = temp;

                storeIndex++;
            }
        }

        float temp = values[right];
        values[right] = values[storeIndex];
        values[storeIndex] = temp;

        if (storeIndex == target) {
            return values[storeIndex];
        }

        if (storeIndex < target) {
            left = storeIndex + 1;
        } else {
            right = storeIndex - 1;
        }
    }

    return values[left];
}
