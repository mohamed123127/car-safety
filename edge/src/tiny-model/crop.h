#pragma once
#include <stdint.h>
/* The eye positions are reused for this long before the face is searched again. */
#define REDETECT_MS 60000

struct FrameResult {
  bool searched;     /* the face was searched in this frame (slow) */
  bool face;         /* eye positions are known */
  float left, right; /* eye scores, higher = more open */
  int ms;            /* processing time */
};

/* Analyzes one baseline JPG held in memory. detect = search the face again. False if the image cannot be read. */
bool analyze_jpeg(uint8_t *data, int len, void *arena, bool detect, FrameResult *r);
