/* Portable eye extractor: Espressif's ESP32-S3 face detector (MSR + MNP, int8) in plain C.
 * The same file is compiled on Kaggle/PC (through eye_extractor.py) and on any ESP32, including Wokwi. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  float   score;          /* 0..1 */
  int32_t box[4];         /* x1, y1, x2, y2 */
  int32_t left_eye[2];    /* x, y - eye on the left side of the image */
  int32_t right_eye[2];
  int32_t nose[2], left_mouth[2], right_mouth[2];
} ee_face_t;

/* Bytes of working memory that ee_detect() needs. Allocate once and keep it. */
size_t ee_arena_size(void);

/* img: width*height*channels bytes, channels = 1 (gray), 2 (RGB565 from the OV2640) or 3 (RGB).
 * min_candidate_score: stage 1 threshold (0..1). Espressif's default is 0.5; lower finds more faces but is slower.
 * Finds the LARGEST face (the driver). Returns 1 if found, 0 if no face, -1 on bad arguments. */
int ee_detect(const uint8_t *img, int width, int height, int channels, float min_candidate_score, void *arena,
              ee_face_t *face);

/* Cuts one eye as a gray square of out_size*out_size pixels.
 * which: 0 = left_eye, 1 = right_eye. ratio: side of the square / distance between the eyes. */
void ee_crop_eye(const uint8_t *img, int width, int height, int channels, const ee_face_t *face, int which,
                 float ratio, uint8_t *out, int out_size);

#ifdef __cplusplus
}
#endif
