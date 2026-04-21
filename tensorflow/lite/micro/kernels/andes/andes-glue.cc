/* Copyright 2025 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/internal/reference/gelu.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/kernels/op_macros.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_utils.h"

namespace tflite {
namespace {

const int kActivationsInputTensor = 0;
const int kActivationsOutputTensor = 0;

struct GeluOpData {
  int8_t lut_int8[256];
  uint8_t lut_uint8[256];
  int16_t lut_int16[513];
};

void* GeluInit(TfLiteContext* context, const char* buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(GeluOpData));
}

TfLiteStatus GeluPrepare(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->user_data != nullptr);
  GeluOpData* data = static_cast<GeluOpData*>(node->user_data);
  const auto* params = static_cast<const TfLiteGeluParams*>(node->builtin_data);

  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* input =
      micro_context->AllocateTempInputTensor(node, kActivationsInputTensor);
  TF_LITE_ENSURE(context, input != nullptr);
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kActivationsOutputTensor);
  TF_LITE_ENSURE(context, output != nullptr);

  if (input->type == kTfLiteInt8) {
    LUTPopulate<int8_t>(input->params.scale, input->params.zero_point,
                        output->params.scale, output->params.zero_point,
                        params->approximate
                            ? reference_ops::GeluTransformApproximate
                            : reference_ops::GeluTransform,
                        data->lut_int8);
  } else if (input->type == kTfLiteUInt8) {
    LUTPopulate<uint8_t>(input->params.scale, input->params.zero_point,
                         output->params.scale, output->params.zero_point,
                         params->approximate
                             ? reference_ops::GeluTransformApproximate
                             : reference_ops::GeluTransform,
                         data->lut_uint8);
  } else if (input->type == kTfLiteInt16) {
    LUTPopulate<int16_t>(input->params.scale, input->params.zero_point,
                         output->params.scale, output->params.zero_point,
                         params->approximate
                             ? reference_ops::GeluTransformApproximate
                             : reference_ops::GeluTransform,
                         data->lut_int16);
  }

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(output);

  return kTfLiteOk;
}

TfLiteStatus GeluEval(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->user_data != nullptr);
  const GeluOpData& data = *(static_cast<const GeluOpData*>(node->user_data));
  const auto* params = static_cast<const TfLiteGeluParams*>(node->builtin_data);

  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kActivationsInputTensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kActivationsOutputTensor);

  switch (input->type) {
    case kTfLiteFloat32: {
      reference_ops::Gelu(tflite::micro::GetTensorShape(input),
                          tflite::micro::GetTensorData<float>(input),
                          params->approximate,
                          tflite::micro::GetTensorShape(output),
                          tflite::micro::GetTensorData<float>(output));
      return kTfLiteOk;
    }
    case kTfLiteInt8: {
      reference_ops::LookupTable(
          tflite::micro::GetTensorData<int8_t>(input),
          MatchingFlatSize(tflite::micro::GetTensorShape(input),
                           tflite::micro::GetTensorShape(output)),
          data.lut_int8, tflite::micro::GetTensorData<int8_t>(output));
      return kTfLiteOk;
    }
    case kTfLiteUInt8: {
      reference_ops::LookupTable(
          tflite::micro::GetTensorData<uint8_t>(input),
          MatchingFlatSize(tflite::micro::GetTensorShape(input),
                           tflite::micro::GetTensorShape(output)),
          data.lut_uint8, tflite::micro::GetTensorData<uint8_t>(output));
      return kTfLiteOk;
    }
    case kTfLiteInt16: {
      reference_ops::LookupTableInt16(
          tflite::micro::GetTensorData<int16_t>(input),
          MatchingFlatSize(tflite::micro::GetTensorShape(input),
                           tflite::micro::GetTensorShape(output)),
          data.lut_int16, tflite::micro::GetTensorData<int16_t>(output));
      return kTfLiteOk;
    }
    default: {
      MicroPrintf("Only float32/int8/uint8/int16 is supported currently, got %s",
                  TfLiteTypeGetName(input->type));
      return kTfLiteError;
    }
  }
}

}  // namespace

TFLMRegistration Register_GELU() {
  return {/*init=*/GeluInit,
          /*free=*/nullptr,
          /*prepare=*/GeluPrepare,
          /*invoke=*/GeluEval,
          /*reset=*/nullptr,
          /*builtin_code=*/32, // BuiltinOperator_CUSTOM
          /*custom_name=*/"andes_gelu"};
}

}  // namespace tflite
