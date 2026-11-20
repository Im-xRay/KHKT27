// class_mapping.h
// Map 15 class ID to Servo Angle (3 bins)

#ifndef CLASS_MAPPING_H
#define CLASS_MAPPING_H

#include <cstdint>

// Class names
const char* CLASS_NAMES[15] = {
    "xoai_xanh", "xoai_chin", "thanh_long_xanh", "thanh_long_chin", "sau_rieng_chin",
    "ca_chua_xanh", "ca_chua_chin", "benh_than_thu", "benh_dom_rong", "benh_nam_hong",
    "benh_suong_mai", "oi_xanh", "oi_chin", "chuoi_xanh", "chuoi_chin"
};

// Servo angles (3 bins)
const int SERVO_UNRIPE = 45;    // Xanh / Qua chin
const int SERVO_RIPE = 90;      // Chin chuan
const int SERVO_DISEASE = 135;  // Benh hai

// Class -> Group mapping
enum FruitGroup {
    GROUP_UNRIPE = 0,
    GROUP_RIPE = 1,
    GROUP_DISEASE = 2
};

// Map class ID to group
FruitGroup getClassGroup(int class_id) {
    // 0,2,5,11,13: xanh (unripe)
    if (class_id == 0 || class_id == 2 || class_id == 5 || class_id == 11 || class_id == 13) {
        return GROUP_UNRIPE;
    }
    
    // 7,8,9,10: benh (disease)
    if (class_id >= 7 && class_id <= 10) {
        return GROUP_DISEASE;
    }
    
    // 1,3,4,6,12,14: chin (ripe)
    return GROUP_RIPE;
}

// Get servo angle for class ID
int getServoAngle(int class_id) {
    FruitGroup g = getClassGroup(class_id);
    
    switch (g) {
        case GROUP_UNRIPE:  return SERVO_UNRIPE;
        case GROUP_RIPE:    return SERVO_RIPE;
        case GROUP_DISEASE: return SERVO_DISEASE;
        default:            return SERVO_RIPE;
    }
}

#endif // CLASS_MAPPING_H
