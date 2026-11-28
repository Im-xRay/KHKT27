#ifndef KHKT_AGRISORT_SORTING_RULES_H
#define KHKT_AGRISORT_SORTING_RULES_H

namespace sorting {

enum class ChuteBin : int {
  kUnripe = 0,
  kRipe = 1,
  kDiseased = 2,
};

constexpr int kAngleUnripe   = 45;
constexpr int kAngleRipe     = 90;
constexpr int kAngleDiseased = 135;

constexpr const char* kClassNames[15] = {
    "mango_unripe",
    "mango_ripe",
    "dragonfruit_unripe",
    "dragonfruit_ripe",
    "durian_ripe",
    "tomato_unripe",
    "tomato_ripe",
    "disease_anthracnose",
    "disease_algal_spot",
    "disease_pink_fungus",
    "disease_powdery_mildew",
    "guava_unripe",
    "guava_ripe",
    "banana_unripe",
    "banana_ripe",
};

constexpr ChuteBin kClassToBin[15] = {
    ChuteBin::kUnripe,    // 0: mango_unripe
    ChuteBin::kRipe,      // 1: mango_ripe
    ChuteBin::kUnripe,    // 2: dragonfruit_unripe
    ChuteBin::kRipe,      // 3: dragonfruit_ripe
    ChuteBin::kRipe,      // 4: durian_ripe
    ChuteBin::kUnripe,    // 5: tomato_unripe
    ChuteBin::kRipe,      // 6: tomato_ripe
    ChuteBin::kDiseased,  // 7: disease_anthracnose
    ChuteBin::kDiseased,  // 8: disease_algal_spot
    ChuteBin::kDiseased,  // 9: disease_pink_fungus
    ChuteBin::kDiseased,  // 10: disease_powdery_mildew
    ChuteBin::kUnripe,    // 11: guava_unripe
    ChuteBin::kRipe,      // 12: guava_ripe
    ChuteBin::kUnripe,    // 13: banana_unripe
    ChuteBin::kRipe,      // 14: banana_ripe
};

inline const char* className(int class_id) {
  if (class_id < 0 || class_id >= 15) return "unknown";
  return kClassNames[class_id];
}

inline int servoAngleForClass(int class_id) {
  if (class_id < 0 || class_id >= 15) return kAngleRipe;
  switch (kClassToBin[class_id]) {
    case ChuteBin::kUnripe:
      return kAngleUnripe;
    case ChuteBin::kDiseased:
      return kAngleDiseased;
    case ChuteBin::kRipe:
    default:
      return kAngleRipe;
  }
}

}  // namespace sorting

#endif  // KHKT_AGRISORT_SORTING_RULES_H
