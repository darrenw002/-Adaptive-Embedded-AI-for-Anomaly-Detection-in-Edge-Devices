
#include "Autoencoder.h"

// --------------------------------------------------
// Constructor
// --------------------------------------------------

Autoencoder::Autoencoder() {
    // Model weights and normalization parameters
    // are stored in ModelWeights.h.
}

// --------------------------------------------------
// ReLU activation
// --------------------------------------------------

float Autoencoder::relu(float value) {
    return (value > 0.0f) ? value : 0.0f;
}

// --------------------------------------------------
// Fully connected layer
// --------------------------------------------------

void Autoencoder::dense(
    const float* input,
    float* output,
    const float* weights,
    const float* biases,
    int inputSize,
    int outputSize
) {
    for (int o = 0; o < outputSize; o++) {
        float sum = biases[o];

        for (int i = 0; i < inputSize; i++) {
            // Weights are stored row-major:
            // weights[o * inputSize + i]
            sum += weights[o * inputSize + i] * input[i];
        }

        output[o] = sum;
    }
}

// --------------------------------------------------
// Calculate reconstruction error
// --------------------------------------------------
float Autoencoder::calculateReconstructionError(
    const float features[ModelWeights::INPUT_SIZE]
) {
    constexpr int INPUT_SIZE = ModelWeights::INPUT_SIZE;
    constexpr int HIDDEN_SIZE_1 = ModelWeights::HIDDEN_SIZE_1;
    constexpr int BOTTLENECK_SIZE = ModelWeights::BOTTLENECK_SIZE;
    constexpr int HIDDEN_SIZE_2 = ModelWeights::HIDDEN_SIZE_2;
    constexpr int OUTPUT_SIZE = ModelWeights::OUTPUT_SIZE;

    float normalizedInput[INPUT_SIZE];
    float layer1[HIDDEN_SIZE_1];
    float layer2[BOTTLENECK_SIZE];
    float layer3[HIDDEN_SIZE_2];
    float reconstruction[OUTPUT_SIZE];

    // 1. Normalize input
    for (int i = 0; i < INPUT_SIZE; i++) {
        normalizedInput[i] =
            (features[i] - ModelWeights::NORMALIZATION_MEAN[i]) /
            ModelWeights::NORMALIZATION_STD[i];
    }

    // 2. Encoder: 112 -> 32
    dense(normalizedInput, layer1,
          &ModelWeights::W1[0][0], ModelWeights::B1,
          INPUT_SIZE, HIDDEN_SIZE_1);

    for (int i = 0; i < HIDDEN_SIZE_1; i++)
        layer1[i] = relu(layer1[i]);

    // 3. Encoder: 32 -> 8
    dense(layer1, layer2,
          &ModelWeights::W2[0][0], ModelWeights::B2,
          HIDDEN_SIZE_1, BOTTLENECK_SIZE);

    for (int i = 0; i < BOTTLENECK_SIZE; i++)
        layer2[i] = relu(layer2[i]);

    // 4. Decoder: 8 -> 32
    dense(layer2, layer3,
          &ModelWeights::W3[0][0], ModelWeights::B3,
          BOTTLENECK_SIZE, HIDDEN_SIZE_2);

    for (int i = 0; i < HIDDEN_SIZE_2; i++)
        layer3[i] = relu(layer3[i]);

    // 5. Decoder: 32 -> 112
    dense(layer3, reconstruction,
          &ModelWeights::W4[0][0], ModelWeights::B4,
          HIDDEN_SIZE_2, OUTPUT_SIZE);

    // 6. Calculate reconstruction error
    float totalError = 0.0f;

    float squaredErrors[OUTPUT_SIZE];

    for (int i = 0; i < OUTPUT_SIZE; i++) {
        float difference = normalizedInput[i] - reconstruction[i];

        squaredErrors[i] = difference * difference;
        totalError += squaredErrors[i];
    }

    // 7. Print the 10 largest contributors
    // Serial.println("\n--- TOP RECONSTRUCTION ERRORS ---");

    bool printed[OUTPUT_SIZE] = {false};

    for (int rank = 0; rank < 10; rank++) {
        int maxIndex = -1;
        float maxError = -1.0f;

        for (int i = 0; i < OUTPUT_SIZE; i++) {
            if (!printed[i] && squaredErrors[i] > maxError) {
                maxError = squaredErrors[i];
                maxIndex = i;
            }
        }

        if (maxIndex >= 0) {
            printed[maxIndex] = true;

            // Serial.printf(
            //     "Feature %d | Input: %.5f | Reconstructed: %.5f | Error: %.5f\n",
            //     maxIndex,
            //     normalizedInput[maxIndex],
            //     reconstruction[maxIndex],
            //     squaredErrors[maxIndex]
            // );
        }
    }

    return totalError / OUTPUT_SIZE;
}

// float Autoencoder::calculateReconstructionError_(
//     const float features[ModelWeights::INPUT_SIZE]
// ) {
//     // Network dimensions
//     constexpr int INPUT_SIZE = ModelWeights::INPUT_SIZE;
//     constexpr int HIDDEN_SIZE_1 = ModelWeights::HIDDEN_SIZE_1;
//     constexpr int BOTTLENECK_SIZE = ModelWeights::BOTTLENECK_SIZE;
//     constexpr int HIDDEN_SIZE_2 = ModelWeights::HIDDEN_SIZE_2;
//     constexpr int OUTPUT_SIZE = ModelWeights::OUTPUT_SIZE;

//     // Intermediate layer buffers
//     float normalizedInput[INPUT_SIZE];

//     float layer1[HIDDEN_SIZE_1];
//     float layer2[BOTTLENECK_SIZE];
//     float layer3[HIDDEN_SIZE_2];
//     float reconstruction[OUTPUT_SIZE];

//     // --------------------------------------------------
//     // 1. Normalize input features
//     // --------------------------------------------------

//     for (int i = 0; i < INPUT_SIZE; i++) {
//         normalizedInput[i] =
//             (features[i] - ModelWeights::NORMALIZATION_MEAN[i]) /
//             ModelWeights::NORMALIZATION_STD[i];
//     }

//     // --------------------------------------------------
//     // 2. Encoder: 112 -> 32
//     // --------------------------------------------------

//     dense(
//         normalizedInput,
//         layer1,
//         &ModelWeights::W1[0][0],
//         ModelWeights::B1,
//         INPUT_SIZE,
//         HIDDEN_SIZE_1
//     );

//     for (int i = 0; i < HIDDEN_SIZE_1; i++) {
//         layer1[i] = relu(layer1[i]);
//     }

//     // --------------------------------------------------
//     // 3. Encoder: 32 -> 8
//     // --------------------------------------------------

//     dense(
//         layer1,
//         layer2,
//         &ModelWeights::W2[0][0],
//         ModelWeights::B2,
//         HIDDEN_SIZE_1,
//         BOTTLENECK_SIZE
//     );

//     for (int i = 0; i < BOTTLENECK_SIZE; i++) {
//         layer2[i] = relu(layer2[i]);
//     }

//     // --------------------------------------------------
//     // 4. Decoder: 8 -> 32
//     // --------------------------------------------------

//     dense(
//         layer2,
//         layer3,
//         &ModelWeights::W3[0][0],
//         ModelWeights::B3,
//         BOTTLENECK_SIZE,
//         HIDDEN_SIZE_2
//     );

//     for (int i = 0; i < HIDDEN_SIZE_2; i++) {
//         layer3[i] = relu(layer3[i]);
//     }

//     // --------------------------------------------------
//     // 5. Decoder: 32 -> 112
//     // --------------------------------------------------

//     dense(
//         layer3,
//         reconstruction,
//         &ModelWeights::W4[0][0],
//         ModelWeights::B4,
//         HIDDEN_SIZE_2,
//         OUTPUT_SIZE
//     );

//     // --------------------------------------------------
//     // 6. Calculate mean squared reconstruction error
//     // --------------------------------------------------

//     float totalError = 0.0f;

//     for (int i = 0; i < OUTPUT_SIZE; i++) {
//         float difference = normalizedInput[i] - reconstruction[i];
//         totalError += difference * difference;
//     }

//     return totalError / OUTPUT_SIZE;
// }

// --------------------------------------------------
// Anomaly classification
// --------------------------------------------------

bool Autoencoder::isAnomaly(
    const float features[ModelWeights::INPUT_SIZE],
    float* reconstructionError
) {
    float error = calculateReconstructionError(features);

    if (reconstructionError != nullptr) {
        *reconstructionError = error;
    }

    return error > ModelWeights::ANOMALY_THRESHOLD;
}

// --------------------------------------------------
// Get anomaly threshold
// --------------------------------------------------

float Autoencoder::getThreshold() const {
    return ModelWeights::ANOMALY_THRESHOLD;
}
