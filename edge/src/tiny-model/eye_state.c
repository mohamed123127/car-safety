/* Open/closed eye model: 4 x (3x3 convolution + ReLU), average pooling, one output. */
#if defined(__GNUC__) && defined(__XTENSA__)
#pragma GCC optimize("O3")
#endif
#include <stdlib.h>
#include <string.h>
#include "eye_state.h"
#include "eye_weights.h"

#define PIXELS (32 * 32)

static int compare(const void *a, const void *b) { return *(const uint8_t *)a - *(const uint8_t *)b; }

/* Same value as numpy.percentile (linear interpolation). */
static double percentile(const uint8_t *sorted, double q) {
  const double pos = q / 100 * (PIXELS - 1);
  const int i = (int)pos;
  return sorted[i] + (pos - i) * (sorted[i + 1] - sorted[i]);
}

float eye_score(const uint8_t *eye) {
  static float buf[2][8 * 16 * 16]; /* the largest layer output */
  static uint8_t sorted[PIXELS];

  /* contrast stretch between the 2nd and 98th percentile, then scale to -1..1, as in the notebook */
  memcpy(sorted, eye, PIXELS);
  qsort(sorted, PIXELS, 1, compare);
  const double lo = percentile(sorted, 2), hi = percentile(sorted, 98);
  float *in = buf[0], *out = buf[1];
  for (int i = 0; i < PIXELS; i++) {
    double v = (eye[i] - lo) / (hi - lo + 1e-6);
    v = v < 0 ? 0 : v > 1 ? 1 : v;
    in[i] = ((uint8_t)(v * 255) - 128) / 128.0f;
  }

  static const int channels[5] = {1, 8, 16, 32, 32}, strides[4] = {2, 2, 2, 1};
  const float *w = eye_weights;
  int size = 32;
  for (int layer = 0; layer < 4; layer++) {
    const int ci = channels[layer], co = channels[layer + 1], s = strides[layer], n = (size - 1) / s + 1;
    const float *bias = w + co * ci * 9;
    float *o = out;
    for (int c = 0; c < co; c++)
      for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) {
          float acc = bias[c];
          for (int k = 0; k < ci; k++)
            for (int i = 0; i < 3; i++) {
              const int iy = y * s + i - 1;
              if (iy < 0 || iy >= size) continue; /* zero padding */
              for (int j = 0; j < 3; j++) {
                const int ix = x * s + j - 1;
                if (ix >= 0 && ix < size) acc += w[((c * ci + k) * 3 + i) * 3 + j] * in[(k * size + iy) * size + ix];
              }
            }
          *o++ = acc > 0 ? acc : 0;
        }
    w = bias + co;
    size = n;
    float *t = in;
    in = out, out = t;
  }

  float score = w[32]; /* bias of the output */
  for (int c = 0; c < 32; c++) {
    float sum = 0;
    for (int i = 0; i < size * size; i++) sum += in[c * size * size + i];
    score += w[c] * sum / (size * size);
  }
  return score;
}
