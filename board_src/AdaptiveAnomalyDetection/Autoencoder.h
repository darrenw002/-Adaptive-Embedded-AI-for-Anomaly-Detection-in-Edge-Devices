
#ifndef AUTOENCODER_H
#define AUTOENCODER_H

#include <Arduino.h>
#include "ModelWeights.h"

class Autoencoder {
public:
    Autoencoder();

    // Run inference on one 112-element feature vector.
    // Returns the mean squared reconstruction error.
    float calculateReconstructionError(
        const float features[ModelWeights::INPUT_SIZE]
    );

    // Returns true if reconstruction error exceeds the threshold.
    bool isAnomaly(
        const float features[ModelWeights::INPUT_SIZE],
        float* reconstructionError = nullptr
    );

    // Get the model's anomaly threshold.
    float getThreshold() const;

private:
    static float relu(float value);

    // Fully connected layer:
    // output[o] = bias[o] + sum(weight[o][i] * input[i])
    static void dense(
        const float* input,
        float* output,
        const float* weights,
        const float* biases,
        int inputSize,
        int outputSize
    );
};

#endif
