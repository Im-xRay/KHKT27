#ifndef KHKT_AGRISORT_BOARD_PINS_H
#define KHKT_AGRISORT_BOARD_PINS_H

// ESP32-S3-CAM OV2640 pin map
namespace pins {

constexpr int kCamPwdn  = -1;
constexpr int kCamReset = -1;
constexpr int kCamXclk  = 10;
constexpr int kCamSda   = 40;
constexpr int kCamScl   = 39;

constexpr int kCamD7    = 48;
constexpr int kCamD6    = 11;
constexpr int kCamD5    = 12;
constexpr int kCamD4    = 14;
constexpr int kCamD3    = 16;
constexpr int kCamD2    = 18;
constexpr int kCamD1    = 17;
constexpr int kCamD0    = 15;
constexpr int kCamVsync = 38;
constexpr int kCamHref  = 47;
constexpr int kCamPclk  = 13;

constexpr int kServoPwm = 2;
constexpr int kStatusLed = 4;

}  // namespace pins

#endif  // KHKT_AGRISORT_BOARD_PINS_H
