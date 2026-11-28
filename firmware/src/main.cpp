#include <Arduino.h>
#include <ESP32Servo.h>
#include <esp_heap_caps.h>

#include "board_pins.h"
#include "camera_driver.h"
#include "sorting_rules.h"
#include "yolo_detector.h"

namespace {

constexpr float kConfThreshold = 0.35f;
constexpr float kIouThreshold  = 0.50f;
constexpr uint32_t kLoopIntervalMs = 2000;

Servo g_chute_servo;
detector::YoloInt8Detector g_detector;
uint8_t* g_rgb_buffer = nullptr;

void actuateChute(int class_id) {
  const int angle = sorting::servoAngleForClass(class_id);
  Serial.printf("[SORT] class=%s -> servo=%d deg\n", sorting::className(class_id), angle);
  digitalWrite(pins::kStatusLed, HIGH);
  g_chute_servo.write(angle);
  delay(400);
  digitalWrite(pins::kStatusLed, LOW);
}

void runCycle() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("[CAM] capture failed");
    return;
  }

  camera_drv::rgb565ResizeToRgb888(fb->buf, fb->width, fb->height, g_rgb_buffer, kModelInputW, kModelInputH);
  esp_camera_fb_return(fb);

  uint32_t infer_ms = 0;
  const auto detections = g_detector.detect(g_rgb_buffer, kConfThreshold, kIouThreshold, &infer_ms);
  Serial.printf("[TFL] %u ms | detections=%u\n", infer_ms, static_cast<unsigned>(detections.size()));

  if (detections.empty()) {
    Serial.println("[SORT] idle (no object detected)");
    return;
  }

  const auto& best = detections.front();
  Serial.printf("[DET] %s (%.2f)\n", sorting::className(best.cls), best.conf);
  actuateChute(best.cls);
}

}  // namespace

void setup() {
  Serial.begin(115200);
  delay(600);
  Serial.println("\n=== KHKT He thong Phan loai Nong san ESP32-S3 ===");

  if (!psramFound()) {
    Serial.println("[SYS] PSRAM required - halted");
    while (true) delay(1000);
  }

  g_rgb_buffer = static_cast<uint8_t*>(
      heap_caps_malloc(kModelInputW * kModelInputH * kModelInputC, MALLOC_CAP_SPIRAM));
  if (!g_rgb_buffer) {
    Serial.println("[SYS] RGB buffer allocation failed");
    while (true) delay(1000);
  }

  pinMode(pins::kStatusLed, OUTPUT);
  digitalWrite(pins::kStatusLed, LOW);

  g_chute_servo.setPeriodHertz(50);
  g_chute_servo.attach(pins::kServoPwm, 500, 2400);
  g_chute_servo.write(sorting::kAngleRipe);

  if (!camera_drv::begin() || !g_detector.begin()) {
    Serial.println("[SYS] hardware/model init failed");
    while (true) delay(1000);
  }
  Serial.println("=== READY ===");
}

void loop() {
  runCycle();
  delay(kLoopIntervalMs);
}
