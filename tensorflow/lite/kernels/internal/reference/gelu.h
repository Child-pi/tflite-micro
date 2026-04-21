/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_GELU_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_GELU_H_

#include <cmath>
#include <cstdint>

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace tflite {
namespace reference_ops {

namespace gelu_internal {
static constexpr float kSqrt1_2 = 0.70710678118654752440f;
static constexpr float kSqrt2dPi = 0.79788456080286535588f;
}  // namespace gelu_internal

inline float GeluTransform(float in) {
  return 0.5f * in * std::erfc(in * -gelu_internal::kSqrt1_2);
}

inline float GeluTransformApproximate(float in) {
  return 0.5f * in *
         (1.f + std::tanh(gelu_internal::kSqrt2dPi *
                          (in + 0.044715f * in * in * in)));
}

template <typename T>
inline void Gelu(const RuntimeShape& input_shape, const T* input_data,
                 bool approximate, const RuntimeShape& output_shape,
                 T* output_data) {
  const int flat_size = MatchingFlatSize(input_shape, output_shape);
  for (int i = 0; i < flat_size; ++i) {
    float in = static_cast<float>(input_data[i]);
    if (approximate) {
      output_data[i] = static_cast<T>(GeluTransformApproximate(in));
    } else {
      output_data[i] = static_cast<T>(GeluTransform(in));
    }
  }
}

inline void LookupTableInt16(const int16_t* input_data, int num_elements,
                             const int16_t* lut, int16_t* output_data) {
  for (int i = 0; i < num_elements; ++i) {
    output_data[i] = LUTLookup(input_data[i], lut);
  }
}

template <typename T>
inline void LookupTable(const T* input_data, int num_elements,
                        const T* lut, T* output_data) {
  for (int i = 0; i < num_elements; ++i) {
    output_data[i] = LUTLookup(input_data[i], lut);
  }
}

}  // namespace reference_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_GELU_H_
