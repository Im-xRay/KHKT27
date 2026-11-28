#ifndef KHKT_AGRISORT_CAMERA_DRIVER_H
#define KHKT_AGRISORT_CAMERA_DRIVER_H

#include <Arduino.h>
#include <esp_camera.h>
#include "board_pins.h"

namespace camera_drv {

inline bool begin() {
  camera_config_t cfg = {};
  cfg.ledc_channel = LEDC_CHANNEL_0;
  cfg.ledc_timer   = LEDC_TIMER_0;

  cfg.pin_pwdn     = pins::kCamPwdn;
  cfg.pin_reset    = pins::kCamReset;
  cfg.pin_xclk     = pins::kCamXclk;
  cfg.pin_sccb_sda = pins::kCamSda;
  cfg.pin_sccb_scl = pins::kCamScl;

  cfg.pin_d0 = pins::kCamD0;
  cfg.pin_d1 = pins::kCamD1;
  cfg.pin_d2 = pins::kCamD2;
  cfg.pin_d3 = pins::kCamD3;
  cfg.pin_d4 = pins::kCamD4;
  cfg.pin_d5 = pins::kCamD5;
  cfg.pin_d6 = pins::kCamD6;
  cfg.pin_d7 = pins::kCamD7;

  cfg.pin_vsync = pins::kCamVsync;
  cfg.pin_href  = pins::kCamHref;
  cfg.pin_pclk  = pins::kCamPclk;

  cfg.xclk_freq_hz = 20000000;
  cfg.pixel_format = PIXFORMAT_RGB565;
  cfg.frame_size   = FRAMESIZE_QVGA;
  cfg.jpeg_quality = 12;
  cfg.fb_count     = 2;
  cfg.fb_location  = CAMERA_FB_IN_PSRAM;
  cfg.grab_mode    = CAMERA_GRAB_LATEST;

  const esp_err_t err = esp_camera_init(&cfg);
  if (err != ESP_OK) {
    Serial.printf("[CAM] init error 0x%x\n", err);
    return false;
  }

  if (sensor_t* sensor = esp_camera_sensor_get()) {
    sensor->set_vflip(sensor, 1);
    sensor->set_whitebal(sensor, 1);
    sensor->set_awb_gain(sensor, 1);
    sensor->set_exposure_ctrl(sensor, 1);
  }
  Serial.println("[CAM] ready (QVGA RGB565)");
  return true;
}

inline void rgb565ResizeToRgb888(const uint8_t* src, int sw, int sh,
                                 uint8_t* dst, int dw, int dh) {
  for (int y = 0; y < dh; ++y) {
    const int sy = (y * sh) / dh;
    const uint16_t* row = reinterpret_cast<const uint16_t*>(src + sy * sw * 2);
    uint8_t* out = dst + y * dw * 3;
    for (int x = 0; x < dw; ++x) {
      const int sx = (x * sw) / dw;
      const uint16_t px = row[sx];
      out[x * 3 + 0] = static_cast<uint8_t>(((px >> 11) & 0x1F) << 3);
      out[x * 3 + 1] = static_cast<uint8_t>(((px >> 5)  & 0x3F) << 2);
      out[x * 3 + 2] = static_cast<uint8_t>(( px        & 0x1F) << 3);
    }
  }
}

}  // namespace camera_drv

#endif  // KHKT_AGRISORT_CAMERA_DRIVER_H
