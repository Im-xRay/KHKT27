// main.cpp
// ESP32-S3 + YOLOv8n INT8 TFLite + Servo sorting
// FULL IMPLEMENTATION (no pseudo-code)

#include <Arduino.h>
#include <vector>
#include <algorithm>
#include <cmath>

#include <esp_camera.h>
#include <ESP32Servo.h>
#include <esp_heap_caps.h>

#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "config_pins.h"
#include "class_mapping.h"
#include "model_data.h"

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------
static constexpr int   kTensorArenaSize = 2560 * 1024;   // 2.5 MB in PSRAM
static constexpr int   kInputW = 192;
static constexpr int   kInputH = 192;
static constexpr int   kInputC = 3;
static constexpr float kConfThresh = 0.35f;
static constexpr float kIouThresh  = 0.50f;

// ---------------------------------------------------------------------------
// Globals
// ---------------------------------------------------------------------------
Servo g_servo;

static tflite::MicroInterpreter* g_interp = nullptr;
static TfLiteTensor* g_input  = nullptr;
static TfLiteTensor* g_output = nullptr;

static uint8_t* g_arena = nullptr;
static uint8_t* g_rgb   = nullptr;   // kInputW*kInputH*3

struct Detection {
  float cx, cy, w, h;
  int   cls;
  float conf;
};

// ---------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------
static bool initCamera() {
  camera_config_t cfg = {};
  cfg.ledc_channel = LEDC_CHANNEL_0;
  cfg.ledc_timer   = LEDC_TIMER_0;

  cfg.pin_pwdn  = PWDN_GPIO_NUM;
  cfg.pin_reset = RESET_GPIO_NUM;
  cfg.pin_xclk  = XCLK_GPIO_NUM;
  cfg.pin_sccb_sda = SIOD_GPIO_NUM;
  cfg.pin_sccb_scl = SIOC_GPIO_NUM;

  cfg.pin_d0 = Y2_GPIO_NUM;
  cfg.pin_d1 = Y3_GPIO_NUM;
  cfg.pin_d2 = Y4_GPIO_NUM;
  cfg.pin_d3 = Y5_GPIO_NUM;
  cfg.pin_d4 = Y6_GPIO_NUM;
  cfg.pin_d5 = Y7_GPIO_NUM;
  cfg.pin_d6 = Y8_GPIO_NUM;
  cfg.pin_d7 = Y9_GPIO_NUM;

  cfg.pin_vsync = VSYNC_GPIO_NUM;
  cfg.pin_href  = HREF_GPIO_NUM;
  cfg.pin_pclk  = PCLK_GPIO_NUM;

  cfg.xclk_freq_hz = 20000000;
  cfg.pixel_format = PIXFORMAT_RGB565;
  cfg.frame_size   = FRAMESIZE_QVGA;      // 320x240 -> downsample to 192
  cfg.jpeg_quality = 12;
  cfg.fb_count     = 2;
  cfg.fb_location  = CAMERA_FB_IN_PSRAM;
  cfg.grab_mode    = CAMERA_GRAB_LATEST;

  esp_err_t err = esp_camera_init(&cfg);
  if (err != ESP_OK) {
    Serial.printf("[CAM] init failed 0x%x\n", err);
    return false;
  }

  sensor_t* s = esp_camera_sensor_get();
  if (s) {
    s->set_vflip(s, 1);
    s->set_brightness(s, 0);
    s->set_contrast(s, 0);
    s->set_saturation(s, 0);
    s->set_whitebal(s, 1);
    s->set_awb_gain(s, 1);
    s->set_exposure_ctrl(s, 1);
  }
  Serial.println("[CAM] OK");
  return true;
}

// ---------------------------------------------------------------------------
// TFLite
// ---------------------------------------------------------------------------
static bool initTFLite() {
  g_arena = (uint8_t*)heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_SPIRAM);
  if (!g_arena) {
    Serial.println("[TFL] arena alloc failed");
    return false;
  }
  Serial.printf("[TFL] arena %d KB @ %p\n", kTensorArenaSize / 1024, g_arena);

  const tflite::Model* model = tflite::GetModel(g_yolo_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("[TFL] schema mismatch %d vs %d\n",
                  model->version(), TFLITE_SCHEMA_VERSION);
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

  static tflite::MicroInterpreter interp(
      model, resolver, g_arena, kTensorArenaSize);
  g_interp = &interp;

  if (g_interp->AllocateTensors() != kTfLiteOk) {
    Serial.println("[TFL] AllocateTensors failed");
    return false;
  }

  g_input  = g_interp->input(0);
  g_output = g_interp->output(0);

  Serial.printf("[TFL] input  dims=%d [%d,%d,%d,%d] type=%d scale=%f zp=%d\n",
      g_input->dims->size,
      g_input->dims->data[0], g_input->dims->data[1],
      g_input->dims->data[2], g_input->dims->data[3],
      g_input->type, g_input->params.scale, g_input->params.zero_point);

  Serial.printf("[TFL] output dims=%d [%d,%d,%d] type=%d scale=%f zp=%d\n",
      g_output->dims->size,
      g_output->dims->data[0],
      g_output->dims->size > 1 ? g_output->dims->data[1] : -1,
      g_output->dims->size > 2 ? g_output->dims->data[2] : -1,
      g_output->type, g_output->params.scale, g_output->params.zero_point);

  Serial.printf("[TFL] used %d / %d bytes\n",
      g_interp->arena_used_bytes(), kTensorArenaSize);
  return true;
}

// ---------------------------------------------------------------------------
// Preprocess: RGB565 -> RGB888 with nearest-neighbour resize
// ---------------------------------------------------------------------------
static void rgb565ToRgb888Resize(const uint8_t* src, int sw, int sh,
                                 uint8_t* dst, int dw, int dh) {
  for (int y = 0; y < dh; ++y) {
    int sy = (y * sh) / dh;
    const uint16_t* row = reinterpret_cast<const uint16_t*>(src + sy * sw * 2);
    uint8_t* out = dst + y * dw * 3;
    for (int x = 0; x < dw; ++x) {
      int sx = (x * sw) / dw;
      uint16_t px = row[sx];
      uint8_t r = (uint8_t)(((px >> 11) & 0x1F) << 3);
      uint8_t g = (uint8_t)(((px >> 5)  & 0x3F) << 2);
      uint8_t b = (uint8_t)(( px        & 0x1F) << 3);
      out[x * 3 + 0] = r;
      out[x * 3 + 1] = g;
      out[x * 3 + 2] = b;
    }
  }
}

// ---------------------------------------------------------------------------
// YOLOv8 head parsing (handles [1,4+nc,N] and [1,N,4+nc])
// ---------------------------------------------------------------------------
static std::vector<Detection> parseOutput(const TfLiteTensor* out) {
  std::vector<Detection> dets;
  if (out->type != kTfLiteInt8) {
    Serial.println("[YOLO] output is not int8");
    return dets;
  }

  const int nc = NUM_CLASSES;
  const int stride = 4 + nc;

  int n_boxes = 0;
  bool channel_major = true;   // [1, 4+nc, N]

  if (out->dims->size == 3) {
    int d1 = out->dims->data[1];
    int d2 = out->dims->data[2];
    if (d1 == stride) { channel_major = true;  n_boxes = d2; }
    else if (d2 == stride) { channel_major = false; n_boxes = d1; }
    else {
      Serial.printf("[YOLO] unexpected dims [%d,%d]\n", d1, d2);
      return dets;
    }
  } else if (out->dims->size == 2) {
    int total = out->dims->data[1];
    n_boxes = total / stride;
    channel_major = false;
  } else {
    Serial.printf("[YOLO] unsupported rank %d\n", out->dims->size);
    return dets;
  }

  const float scale = out->params.scale;
  const int   zp    = out->params.zero_point;
  const int8_t* d   = out->data.int8;

  auto at = [&](int cls_idx, int box) -> float {
    int idx = channel_major ? (cls_idx * n_boxes + box)
                            : (box * stride + cls_idx);
    return (d[idx] - zp) * scale;
  };

  for (int i = 0; i < n_boxes; ++i) {
    int best_cls = 0;
    float best = -1e9f;
    for (int c = 0; c < nc; ++c) {
      float v = at(4 + c, i);
      if (v > best) { best = v; best_cls = c; }
    }
    // Ultralytics TFLite head outputs already-sigmoided scores in [0,1]
    float conf = best;
    if (conf < 0.0f || conf > 1.0f) conf = 1.0f / (1.0f + expf(-best));

    if (conf < kConfThresh) continue;

    float cx = at(0, i) / (float)kInputW;
    float cy = at(1, i) / (float)kInputH;
    float w  = at(2, i) / (float)kInputW;
    float h  = at(3, i) / (float)kInputH;

    if (w <= 0.0f || h <= 0.0f) continue;

    dets.push_back({cx, cy, w, h, best_cls, conf});
  }

  return dets;
}

static float iou(const Detection& a, const Detection& b) {
  float ax1 = a.cx - a.w * 0.5f, ay1 = a.cy - a.h * 0.5f;
  float ax2 = a.cx + a.w * 0.5f, ay2 = a.cy + a.h * 0.5f;
  float bx1 = b.cx - b.w * 0.5f, by1 = b.cy - b.h * 0.5f;
  float bx2 = b.cx + b.w * 0.5f, by2 = b.cy + b.h * 0.5f;

  float ix1 = fmaxf(ax1, bx1), iy1 = fmaxf(ay1, by1);
  float ix2 = fminf(ax2, bx2), iy2 = fminf(ay2, by2);

  if (ix2 <= ix1 || iy2 <= iy1) return 0.0f;

  float inter = (ix2 - ix1) * (iy2 - iy1);
  float uni   = a.w * a.h + b.w * b.h - inter;
  return (uni > 0.0f) ? (inter / uni) : 0.0f;
}

static std::vector<Detection> nms(std::vector<Detection> in, float thr) {
  std::sort(in.begin(), in.end(),
            [](const Detection& a, const Detection& b) { return a.conf > b.conf; });

  std::vector<Detection> keep;
  std::vector<bool> dead(in.size(), false);

  for (size_t i = 0; i < in.size(); ++i) {
    if (dead[i]) continue;
    keep.push_back(in[i]);
    for (size_t j = i + 1; j < in.size(); ++j) {
      if (dead[j]) continue;
      if (iou(in[i], in[j]) > thr) dead[j] = true;
    }
  }
  return keep;
}

// ---------------------------------------------------------------------------
// Servo
// ---------------------------------------------------------------------------
static void actuate(int cls) {
  int angle = getServoAngle(cls);
  Serial.printf("[ACT] cls=%d (%s) -> %d deg\n", cls, CLASS_NAMES[cls], angle);

  digitalWrite(LED_PIN, HIGH);
  g_servo.write(angle);
  delay(400);
  digitalWrite(LED_PIN, LOW);
}

// ---------------------------------------------------------------------------
// One inference cycle
// ---------------------------------------------------------------------------
static void runOnce() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("[IMG] capture failed");
    return;
  }

  if (!g_rgb) {
    g_rgb = (uint8_t*)heap_caps_malloc(kInputW * kInputH * 3, MALLOC_CAP_SPIRAM);
    if (!g_rgb) {
      Serial.println("[IMG] rgb buffer alloc failed");
      esp_camera_fb_return(fb);
      return;
    }
  }

  rgb565ToRgb888Resize(fb->buf, fb->width, fb->height, g_rgb, kInputW, kInputH);

  const int n_pix = kInputW * kInputH;
  esp_camera_fb_return(fb);

  const float in_scale = g_input->params.scale;
  const int   in_zp    = g_input->params.zero_point;
  int8_t* in_data = g_input->data.int8;

  // Quantize per-channel (RGB order)
  for (int i = 0; i < n_pix; ++i) {
    for (int c = 0; c < 3; ++c) {
      int idx = i * 3 + c;
      int q = (int)lroundf((float)g_rgb[idx] / 255.0f / in_scale) + in_zp;
      if (q < -128) q = -128;
      if (q > 127) q = 127;
      // NHWC layout
      in_data[idx] = (int8_t)q;
    }
  }

  uint32_t t0 = millis();
  if (g_interp->Invoke() != kTfLiteOk) {
    Serial.println("[TFL] Invoke failed");
    return;
  }
  uint32_t dt = millis() - t0;
  Serial.printf("[TFL] invoke %u ms\n", dt);

  auto raw   = parseOutput(g_output);
  auto final = nms(raw, kIouThresh);

  Serial.printf("[DET] %u raw -> %u kept\n",
                (unsigned)raw.size(), (unsigned)final.size());

  if (final.empty()) {
    Serial.println("[DET] none -> default RIPE");
    actuate(1);
    return;
  }

  Serial.printf("[DET] best=%s conf=%.2f\n",
                CLASS_NAMES[final[0].cls], final[0].conf);
  actuate(final[0].cls);
}

// ---------------------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  delay(800);
  Serial.println("\n=== ESP32-S3 Agri Sorter ===");

  if (!psramFound()) {
    Serial.println("[SYS] PSRAM missing - halt");
    while (true) delay(1000);
  }
  Serial.printf("[SYS] PSRAM free: %u KB\n", ESP.getFreePsram() / 1024);

  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  g_servo.setPeriodHertz(50);
  g_servo.attach(SERVO_PIN, 500, 2400);
  g_servo.write(SERVO_RIPE);
  Serial.println("[SYS] servo at 90");

  if (!initCamera()) { while (true) delay(1000); }
  if (!initTFLite()) { while (true) delay(1000); }

  Serial.println("=== READY ===\n");
}

void loop() {
  runOnce();
  delay(2500);
}
