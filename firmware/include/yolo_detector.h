#ifndef KHKT_AGRISORT_YOLO_DETECTOR_H
#define KHKT_AGRISORT_YOLO_DETECTOR_H

#include <Arduino.h>
#include <esp_heap_caps.h>
#include <algorithm>
#include <cmath>
#include <vector>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_data.h"

namespace detector {

struct Detection {
  float cx, cy, w, h;
  int cls;
  float conf;
};

class YoloInt8Detector {
 public:
  static constexpr int kArenaBytes = 2560 * 1024;

  bool begin() {
    arena_ = static_cast<uint8_t*>(heap_caps_malloc(kArenaBytes, MALLOC_CAP_SPIRAM));
    if (!arena_) {
      Serial.println("[TFL] PSRAM arena allocation failed");
      return false;
    }

    const tflite::Model* model = tflite::GetModel(kModelData);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
      Serial.printf("[TFL] schema mismatch %d != %d\n", model->version(), TFLITE_SCHEMA_VERSION);
      return false;
    }

    static tflite::MicroMutableOpResolver<12> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddMaxPool2D();
    resolver.AddReshape();
    resolver.AddConcatenation();
    resolver.AddQuantize();
    resolver.AddDequantize();
    resolver.AddAdd();
    resolver.AddMul();
    resolver.AddPad();
    resolver.AddStridedSlice();
    resolver.AddLogistic();

    static tflite::MicroInterpreter static_interp(model, resolver, arena_, kArenaBytes);
    interp_ = &static_interp;

    if (interp_->AllocateTensors() != kTfLiteOk) {
      Serial.println("[TFL] AllocateTensors failed");
      return false;
    }

    input_  = interp_->input(0);
    output_ = interp_->output(0);
    Serial.printf("[TFL] ready (arena used %u / %d bytes)\n",
                  static_cast<unsigned>(interp_->arena_used_bytes()), kArenaBytes);
    return true;
  }

  std::vector<Detection> detect(const uint8_t* rgb888, float conf_thresh, float iou_thresh, uint32_t* out_ms = nullptr) {
    const int pixels = kModelInputW * kModelInputH;
    const float in_scale = input_->params.scale;
    const int in_zp      = input_->params.zero_point;
    int8_t* dst          = input_->data.int8;

    for (int i = 0; i < pixels * kModelInputC; ++i) {
      int q = static_cast<int>(lroundf(static_cast<float>(rgb888[i]) / 255.0f / in_scale)) + in_zp;
      dst[i] = static_cast<int8_t>(std::max(-128, std::min(127, q)));
    }

    const uint32_t t0 = millis();
    if (interp_->Invoke() != kTfLiteOk) {
      Serial.println("[TFL] Invoke failed");
      return {};
    }
    if (out_ms) *out_ms = millis() - t0;

    return applyNms(decodeOutput(conf_thresh), iou_thresh);
  }

 private:
  static float boxIou(const Detection& a, const Detection& b) {
    const float ax1 = a.cx - a.w * 0.5f, ay1 = a.cy - a.h * 0.5f;
    const float ax2 = a.cx + a.w * 0.5f, ay2 = a.cy + a.h * 0.5f;
    const float bx1 = b.cx - b.w * 0.5f, by1 = b.cy - b.h * 0.5f;
    const float bx2 = b.cx + b.w * 0.5f, by2 = b.cy + b.h * 0.5f;

    const float ix1 = fmaxf(ax1, bx1), iy1 = fmaxf(ay1, by1);
    const float ix2 = fminf(ax2, bx2), iy2 = fminf(ay2, by2);
    if (ix2 <= ix1 || iy2 <= iy1) return 0.0f;

    const float inter = (ix2 - ix1) * (iy2 - iy1);
    const float uni   = a.w * a.h + b.w * b.h - inter;
    return (uni > 0.0f) ? (inter / uni) : 0.0f;
  }

  std::vector<Detection> decodeOutput(float conf_thresh) const {
    std::vector<Detection> raw;
    if (output_->type != kTfLiteInt8) return raw;

    const int stride = 4 + kNumClasses;
    int n_boxes = 0;
    bool channel_major = true;

    if (output_->dims->size == 3) {
      const int d1 = output_->dims->data[1];
      const int d2 = output_->dims->data[2];
      if (d1 == stride) {
        channel_major = true;
        n_boxes = d2;
      } else if (d2 == stride) {
        channel_major = false;
        n_boxes = d1;
      } else {
        return raw;
      }
    } else if (output_->dims->size == 2) {
      n_boxes = output_->dims->data[1] / stride;
      channel_major = false;
    } else {
      return raw;
    }

    const float scale   = output_->params.scale;
    const int zp        = output_->params.zero_point;
    const int8_t* data  = output_->data.int8;

    auto at = [&](int ch, int box) -> float {
      const int idx = channel_major ? (ch * n_boxes + box) : (box * stride + ch);
      return (data[idx] - zp) * scale;
    };

    for (int i = 0; i < n_boxes; ++i) {
      int best_cls = 0;
      float best_score = -1e9f;
      for (int c = 0; c < kNumClasses; ++c) {
        const float v = at(4 + c, i);
        if (v > best_score) {
          best_score = v;
          best_cls = c;
        }
      }
      float conf = best_score;
      if (conf < 0.0f || conf > 1.0f) {
        conf = 1.0f / (1.0f + expf(-best_score));
      }
      if (conf < conf_thresh) continue;

      const float w = at(2, i) / static_cast<float>(kModelInputW);
      const float h = at(3, i) / static_cast<float>(kModelInputH);
      if (w <= 0.0f || h <= 0.0f) continue;

      raw.push_back({
          at(0, i) / static_cast<float>(kModelInputW),
          at(1, i) / static_cast<float>(kModelInputH),
          w,
          h,
          best_cls,
          conf,
      });
    }
    return raw;
  }

  static std::vector<Detection> applyNms(std::vector<Detection> candidates, float iou_thresh) {
    std::sort(candidates.begin(), candidates.end(),
              [](const Detection& a, const Detection& b) { return a.conf > b.conf; });

    std::vector<Detection> kept;
    std::vector<bool> suppressed(candidates.size(), false);
    for (size_t i = 0; i < candidates.size(); ++i) {
      if (suppressed[i]) continue;
      kept.push_back(candidates[i]);
      for (size_t j = i + 1; j < candidates.size(); ++j) {
        if (!suppressed[j] && boxIou(candidates[i], candidates[j]) > iou_thresh) {
          suppressed[j] = true;
        }
      }
    }
    return kept;
  }

  uint8_t* arena_ = nullptr;
  tflite::MicroInterpreter* interp_ = nullptr;
  TfLiteTensor* input_  = nullptr;
  TfLiteTensor* output_ = nullptr;
};

}  // namespace detector

#endif  // KHKT_AGRISORT_YOLO_DETECTOR_H
