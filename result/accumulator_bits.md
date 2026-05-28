# TFLM Fully Connected Reference Op Accumulator Bits

Based on the study of the TensorFlow Lite for Microcontrollers (TFLM) reference implementation of the `FULLY_CONNECTED` operator, the accumulator bit-widths for different data types are as follows:

## 1. Float32
- **Input Type**: `float` (32-bit)
- **Filter Type**: `float` (32-bit)
- **Accumulator Type**: `float` (32-bit)
- **Reference Code**: `tensorflow/lite/kernels/internal/reference/fully_connected.h`
```cpp
      float total = 0.f;
      for (int d = 0; d < accum_depth; ++d) {
        total += input_data[b * accum_depth + d] *
                 weights_data[out_c * accum_depth + d];
      }
```

## 2. Int8 (Quantized)
- **Input Type**: `int8_t` (8-bit)
- **Filter Type**: `int8_t` (8-bit)
- **Bias Type**: `int32_t` (32-bit)
- **Accumulator Type**: `int32_t` (32-bit)
- **Reference Code**: `tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h`
```cpp
    for (int out_c = 0; out_c < output_depth; ++out_c) {
      BiasType acc = 0; // BiasType is int32_t for Int8 input
      for (int d = 0; d < accum_depth; ++d) {
        int32_t input_val = input_data[b * accum_depth + d];
        int32_t filter_val = filter_data[out_c * accum_depth + d];
        acc += filter_val * (input_val + input_offset);
      }
```

## 3. Int16 (Quantized)
- **Input Type**: `int16_t` (16-bit)
- **Filter Type**: `int8_t` (8-bit)
- **Bias Type**: `int32_t` (32-bit) or `int64_t` (64-bit)
- **Accumulator Type**: `int32_t` (32-bit) or `int64_t` (64-bit), depending on the bias type.
- **Reference Code**: `tensorflow/lite/micro/kernels/fully_connected.cc`
```cpp
    case kTfLiteInt16: {
      switch (filter->type) {
        case kTfLiteInt8: {
          if (bias == nullptr || bias->type == kTfLiteInt32) {
            // Uses 32-bit accumulator
            tflite::reference_integer_ops::FullyConnected(...)
          } else if (bias->type == kTfLiteInt64) {
            // Uses 64-bit accumulator
            tflite::reference_integer_ops::FullyConnected(...)
          }
```
In `tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h`:
```cpp
template <typename InputType, typename WeightType, typename OutputType,
          typename BiasType>
void FullyConnected(...) {
  // ...
  for (int b = 0; b < batches; ++b) {
    for (int out_c = 0; out_c < output_depth; ++out_c) {
      BiasType acc = 0;
      for (int d = 0; d < accum_depth; ++d) {
        int32_t input_val = input_data[b * accum_depth + d];
        int32_t filter_val = filter_data[out_c * accum_depth + d];
        acc += (filter_val + filter_offset) * (input_val + input_offset);
      }
```

## Summary
| Input Type | Filter Type | Accumulator Type | Bits |
|------------|-------------|------------------|------|
| Float32    | Float32     | float            | 32   |
| Int8       | Int8        | int32_t          | 32   |
| Int16      | Int8        | int32_t/int64_t  | 32/64|
