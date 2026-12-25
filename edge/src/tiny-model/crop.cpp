#include <JPEGDEC.h>
#include <esp_timer.h>
#include <stdlib.h>
#include <string.h>
#include "crop.h"
#include "eye_extractor.h"
#include "eye_state.h"

#define FW 320 /* camera frame */
#define FH 240
#define EYE_SIZE 32 /* must equal your eye model's input size */
#define EYE_RATIO 0.8f
#define MIN_CANDIDATE 0.2f

static JPEGDEC jpeg; /* too large for the stack */

struct Image { uint16_t *px; int w, h; };

static int jpg_draw(JPEGDRAW *d) {
  Image *im = (Image *)d->pUser;
  for (int y = 0; y < d->iHeight && d->y + y < im->h; y++) {
    int n = d->iWidth;
    if (d->x + n > im->w) n = im->w - d->x;
    if (n > 0) memcpy(im->px + (d->y + y) * im->w + d->x, d->pPixels + y * d->iWidth, n * 2);
  }
  return 1;
}

/* Decodes a JPG, scaled down by 2, 4 or 8 when that still leaves enough detail for the 320x240 frame. */
static bool decode_opened(Image *im, int *orientation) {
  if (jpeg.getJPEGType() != JPEG_MODE_BASELINE) { /* progressive would only give a 1/8 size picture */
    jpeg.close();
    return false;
  }
  int w = jpeg.getWidth(), h = jpeg.getHeight(), o = jpeg.getOrientation();
  int ow = o >= 5 ? h : w, oh = o >= 5 ? w : h; /* size once it is upright */
  float fit = (float)FW / ow < (float)FH / oh ? (float)FW / ow : (float)FH / oh;
  int div = 1, opt = 0;
  /* keep at least twice the frame size, so that resizing averages pixels instead of skipping them */
  if (fit <= 1.0f / 16) div = 8, opt = JPEG_SCALE_EIGHTH;
  else if (fit <= 0.125f) div = 4, opt = JPEG_SCALE_QUARTER;
  else if (fit <= 0.25f) div = 2, opt = JPEG_SCALE_HALF;
  im->w = w / div;
  im->h = h / div;
  *orientation = o;
  im->px = (uint16_t *)calloc((size_t)im->w * im->h, 2);
  bool ok = false;
  if (im->px) {
    jpeg.setPixelType(RGB565_LITTLE_ENDIAN);
    jpeg.setUserPointer(im);
    ok = jpeg.decode(0, 0, opt) == 1;
  }
  jpeg.close();
  if (!ok) free(im->px);
  return ok;
}

/* Turns the picture upright (EXIF), adds black borders up to 4:3 and resizes to 320x240 RGB. */
static void to_frame(const Image *im, int o, uint8_t *frame) {
  const int ow = o >= 5 ? im->h : im->w, oh = o >= 5 ? im->w : im->h;
  const float scale = (float)FW / ow < (float)FH / oh ? (float)FW / ow : (float)FH / oh;
  const int dw = (int)(ow * scale + 0.5f), dh = (int)(oh * scale + 0.5f);
  const int left = (FW - dw) / 2, top = (FH - dh) / 2;
  memset(frame, 0, FW * FH * 3);
  if (dw == im->w && dh == im->h && (o < 2 || o > 8)) { /* already the right size: only convert the colours */
    for (int y = 0; y < dh; y++) {
      const uint16_t *p = im->px + y * im->w;
      uint8_t *q = frame + ((top + y) * FW + left) * 3;
      for (int x = 0; x < dw; x++, p++, q += 3)
        q[0] = (*p >> 11) << 3, q[1] = ((*p >> 5) & 63) << 2, q[2] = (*p & 31) << 3;
    }
    return;
  }
  for (int y = 0; y < dh; y++) {
    int v0 = y * oh / dh, v1 = (y + 1) * oh / dh;
    if (v1 <= v0) v1 = v0 + 1;
    for (int x = 0; x < dw; x++) {
      int u0 = x * ow / dw, u1 = (x + 1) * ow / dw;
      if (u1 <= u0) u1 = u0 + 1;
      int r = 0, g = 0, b = 0, n = 0;
      for (int v = v0; v < v1; v++)
        for (int u = u0; u < u1; u++, n++) {
          int sx = u, sy = v;
          switch (o) {
            case 2: sx = im->w - 1 - u; break;
            case 3: sx = im->w - 1 - u; sy = im->h - 1 - v; break;
            case 4: sy = im->h - 1 - v; break;
            case 5: sx = v; sy = u; break;
            case 6: sx = v; sy = im->h - 1 - u; break;
            case 7: sx = im->w - 1 - v; sy = im->h - 1 - u; break;
            case 8: sx = im->w - 1 - v; sy = u; break;
          }
          const uint16_t p = im->px[sy * im->w + sx];
          r += (p >> 11) << 3;
          g += ((p >> 5) & 63) << 2;
          b += (p & 31) << 3;
        }
      uint8_t *q = frame + ((top + y) * FW + left + x) * 3;
      q[0] = r / n, q[1] = g / n, q[2] = b / n;
    }
  }
}

bool analyze_jpeg(uint8_t *data, int len, void *arena, bool detect, FrameResult *r) {
  static ee_face_t face; /* where the eyes were found last */
  static bool have_face = false;
  static int64_t found_at = 0;
  *r = {};
  const int64_t start = esp_timer_get_time();
  Image im;
  int o;
  if (!jpeg.openRAM(data, len, jpg_draw) || !decode_opened(&im, &o)) return false;
  uint8_t *frame = (uint8_t *)malloc(FW * FH * 3);
  if (!frame) {
    free(im.px);
    return false;
  }
  to_frame(&im, o, frame);
  free(im.px);
  if (detect || !have_face || start - found_at > REDETECT_MS * 1000LL) {
    r->searched = true;
    have_face = ee_detect(frame, FW, FH, 3, MIN_CANDIDATE, arena, &face) == 1;
    found_at = start;
  }
  r->face = have_face;
  if (have_face) {
    uint8_t eye[EYE_SIZE * EYE_SIZE];
    ee_crop_eye(frame, FW, FH, 3, &face, 0, EYE_RATIO, eye, EYE_SIZE);
    r->left = eye_score(eye);
    ee_crop_eye(frame, FW, FH, 3, &face, 1, EYE_RATIO, eye, EYE_SIZE);
    r->right = eye_score(eye);
  }
  free(frame);
  r->ms = (int)((esp_timer_get_time() - start) / 1000);
  return true;
}
