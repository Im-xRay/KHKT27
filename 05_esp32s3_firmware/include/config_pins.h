// config_pins.h
// ESP32-S3 CAM & Servo Pin Configuration

#ifndef CONFIG_PINS_H
#define CONFIG_PINS_H

// ESP32-S3 Camera pins (typical ESP32-S3-CAM module)
#define PWDN_GPIO_NUM     -1
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM     10
#define SIOD_GPIO_NUM     40
#define SIOC_GPIO_NUM     39

#define Y9_GPIO_NUM       48
#define Y8_GPIO_NUM       11
#define Y7_GPIO_NUM       12
#define Y6_GPIO_NUM       14
#define Y5_GPIO_NUM       16
#define Y4_GPIO_NUM       18
#define Y3_GPIO_NUM       17
#define Y2_GPIO_NUM       15
#define VSYNC_GPIO_NUM    38
#define HREF_GPIO_NUM     47
#define PCLK_GPIO_NUM     13

// Servo pin
#define SERVO_PIN         2

// LED indicator
#define LED_PIN           4

#endif // CONFIG_PINS_H
