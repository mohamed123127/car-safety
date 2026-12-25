#if defined(__GNUC__) && defined(__XTENSA__)
#pragma GCC optimize("O3") /* Arduino builds with -Os by default */
#endif
#include "eye_extractor.h"
#include "eye_model_data.h"
#include <math.h>
#include <string.h>

#define MAX_BOXES 10
typedef struct { float score; int box[4]; int kp[10]; } cand_t;

static inline int8_t sat8(int32_t v) { return v > 127 ? 127 : v < -128 ? -128 : (int8_t)v; }
/* round half up, as on the ESP32-S3 */
static inline int32_t rshift(int32_t v, int s) { return s > 0 ? (v + (1 << (s - 1))) >> s : v * (1 << -s); }
static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

/* channels: 1 = gray, 2 = RGB565 big-endian (what the OV2640 driver returns), 3 = RGB888 */
static inline void get_rgb(const uint8_t *p, int ch, int *r, int *g, int *b) {
  if (ch == 1) {
    *r = *g = *b = p[0];
  } else if (ch == 2) {
    *r = p[0] & 0xF8;
    *g = ((p[0] & 7) << 5) | ((p[1] & 0xE0) >> 3);
    *b = (p[1] & 0x1F) << 3;
  } else {
    *r = p[0], *g = p[1], *b = p[2];
  }
}

static void conv(const ee_op_t *op, const ee_tensor_t *ti, const ee_tensor_t *to, const int8_t *in, int8_t *out) {
  const int k = op->k, s = op->stride, ci = ti->c, co = to->c, sh = op->shift, lo = op->relu ? 0 : -128;
  for (int y = 0; y < to->h; y++) {
    for (int x = 0; x < to->w; x++) {
      const int y0 = y * s - op->pad_top, x0 = x * s - op->pad_left;
      const int ka = y0 < 0 ? -y0 : 0, kb = y0 + k > ti->h ? ti->h - y0 : k;
      const int la = x0 < 0 ? -x0 : 0, lb = x0 + k > ti->w ? ti->w - x0 : k;
      for (int o = 0; o < co; o++) {
        int32_t acc = op->b ? op->b[o] : 0;
        if (op->depthwise) {
          for (int i = ka; i < kb; i++) {
            const int8_t *p = in + ((y0 + i) * ti->w + x0 + la) * ci + o;
            const int8_t *w = op->w + (i * k + la) * co + o;
            for (int j = la; j < lb; j++, p += ci, w += co) acc += (int32_t)*p * *w;
          }
        } else {
          const int8_t *wo = op->w + (size_t)o * k * k * ci;
          for (int i = ka; i < kb; i++) {
            const int8_t *p = in + ((y0 + i) * ti->w + x0 + la) * ci;
            const int8_t *w = wo + (i * k + la) * ci;
            for (int n = (lb - la) * ci; n > 0; n--) acc += (int32_t)*p++ * *w++;
          }
        }
        int32_t v = rshift(acc, sh);
        *out++ = v < lo ? lo : v > 127 ? 127 : (int8_t)v;
      }
    }
  }
}

static void run(const ee_op_t *ops, int n, const ee_tensor_t *t, int8_t *a) {
  for (; n > 0; n--, ops++) {
    const ee_tensor_t *ti = &t[ops->in], *to = &t[ops->out];
    const int8_t *in = a + ti->offset;
    int8_t *out = a + to->offset;
    const int px = to->h * to->w;
    if (ops->type == EE_CONV) {
      conv(ops, ti, to, in, out);
    } else if (ops->type == EE_PRELU) {
      for (int i = 0; i < px; i++)
        for (int c = 0; c < to->c; c++, in++)
          *out++ = sat8(*in < 0 ? rshift((int32_t)*in * ops->w[c], ops->shift) : rshift(*in, ops->relu));
    } else {
      const ee_tensor_t *src[3] = {ti, &t[ops->more[0]], &t[ops->more[1]]};
      for (int i = 0; i < px; i++)
        for (int j = 0; j < 3; j++) {
          memcpy(out, a + src[j]->offset + i * src[j]->c, src[j]->c);
          out += src[j]->c;
        }
    }
  }
}

/* Nearest-neighbour resize of a crop, then BGR order and x0.5 scaling, as ESP-DL does. */
static void load_input(const uint8_t *img, int W, int H, int ch, const int *crop, const ee_tensor_t *t, int8_t *in,
                       float *sx, float *sy) {
  const int cw = crop[2] - crop[0], chh = crop[3] - crop[1];
  *sx = (float)cw / t->w;
  *sy = (float)chh / t->h;
  (void)H;
  for (int y = 0; y < t->h; y++) {
    int yy = (int)(y * *sy);
    const uint8_t *row = img + (size_t)((yy < chh ? yy : chh - 1) + crop[1]) * W * ch;
    for (int x = 0; x < t->w; x++) {
      int xx = (int)(x * *sx);
      const uint8_t *p = row + ((xx < cw ? xx : cw - 1) + crop[0]) * ch;
      int c[3];
      get_rgb(p, ch, &c[2], &c[1], &c[0]);
      for (int j = 0; j < 3; j++) {
        const int v = (c[j] + 1) >> 1;
        *in++ = (int8_t)(v > 127 ? 127 : v);
      }
    }
  }
}

static int insert(cand_t *l, int n, const cand_t *c) { /* sorted by score, best first */
  int i = n < MAX_BOXES ? n : MAX_BOXES;
  while (i > 0 && l[i - 1].score < c->score) i--;
  if (i >= MAX_BOXES) return n;
  int last = n < MAX_BOXES ? n : MAX_BOXES - 1;
  for (int j = last; j > i; j--) l[j] = l[j - 1];
  l[i] = *c;
  return n < MAX_BOXES ? n + 1 : n;
}

static float iou(const int *a, const int *b) {
  int x1 = a[0] > b[0] ? a[0] : b[0], y1 = a[1] > b[1] ? a[1] : b[1];
  int x2 = a[2] < b[2] ? a[2] : b[2], y2 = a[3] < b[3] ? a[3] : b[3];
  if (x2 < x1 || y2 < y1) return 0;
  float i = (float)(x2 - x1 + 1) * (y2 - y1 + 1);
  return i / ((float)(a[2] - a[0] + 1) * (a[3] - a[1] + 1) + (float)(b[2] - b[0] + 1) * (b[3] - b[1] + 1) - i);
}

/* insert with non-maximum suppression done on the fly, so no candidate list has to be stored */
static int insert_nms(cand_t *l, int n, const cand_t *c) {
  for (int i = 0; i < n; i++)
    if (l[i].score >= c->score && iou(l[i].box, c->box) > 0.5f) return n;
  int k = 0;
  for (int i = 0; i < n; i++)
    if (l[i].score >= c->score || iou(l[i].box, c->box) <= 0.5f) l[k++] = l[i];
  return insert(l, k, c);
}

static float dq(int8_t v, int e) { return ldexpf((float)v, e); }

static int stage1(const int8_t *a, float min_score, int si, int bi, int stride, const int *anchor, float sx, float sy, cand_t *l, int n) {
  const ee_tensor_t *ts = &msr_tensors[si], *tb = &msr_tensors[bi];
  const int8_t *s = a + ts->offset, *b = a + tb->offset;
  const float min_logit = ldexpf(-logf(1.f / min_score - 1.f), -ts->exponent);
  for (int y = 0; y < ts->h; y++)
    for (int x = 0; x < ts->w; x++)
      for (int k = 0; k < 2; k++, s++, b += 4) {
        if (*s <= min_logit) continue;
        const int cy = y * stride + 9, cx = x * stride + 9, A = anchor[k];
        cand_t c = {0};
        c.score = 1.f / (1.f + expf(-dq(*s, ts->exponent)));
        c.box[0] = (int)((cx - (A >> 1) + A * dq(b[0], tb->exponent)) * sx);
        c.box[1] = (int)((cy - (A >> 1) + A * dq(b[1], tb->exponent)) * sy);
        c.box[2] = (int)((cx + A - (A >> 1) + A * dq(b[2], tb->exponent)) * sx);
        c.box[3] = (int)((cy + A - (A >> 1) + A * dq(b[3], tb->exponent)) * sy);
        n = insert_nms(l, n, &c);
      }
  return n;
}

size_t ee_arena_size(void) { return EE_ARENA_BYTES; }

int ee_detect(const uint8_t *img, int W, int H, int ch, float min_candidate_score, void *arena, ee_face_t *face) {
  if (!(min_candidate_score > 0.f && min_candidate_score < 1.f)) return -1;
  if (!img || !arena || !face || W < 16 || H < 16 || ch < 1 || ch > 3) return -1;
  int8_t *a = (int8_t *)arena;
  cand_t c1[MAX_BOXES], best = {0};
  int n1 = 0, best_area = 0;
  float sx, sy;
  const int full[4] = {0, 0, W, H}, small[2] = {16, 32}, large[2] = {64, 128};

  /* stage 1: candidates on the whole frame, 160x120 */
  load_input(img, W, H, ch, full, &msr_tensors[0], a + msr_tensors[0].offset, &sx, &sy);
  run(msr_ops, MSR_N_OPS, msr_tensors, a);
  n1 = stage1(a, min_candidate_score, MSR_SCORE0, MSR_BOX0, 8, small, sx, sy, c1, n1);
  n1 = stage1(a, min_candidate_score, MSR_SCORE1, MSR_BOX1, 16, large, sx, sy, c1, n1);

  /* stage 2: check each candidate at 48x48 and get the eye points */
  for (int i = 0; i < n1; i++) {
    const int *b = c1[i].box;
    const int w = b[2] - b[0], h = b[3] - b[1], side = w > h ? w : h;
    int r[4] = {((b[0] + b[2]) >> 1) - (side >> 1), ((b[1] + b[3]) >> 1) - (side >> 1), 0, 0};
    r[2] = r[0] + side;
    r[3] = r[1] + side;
    r[0] = clampi(r[0], 0, W - 1), r[2] = clampi(r[2], 0, W - 1);
    r[1] = clampi(r[1], 0, H - 1), r[3] = clampi(r[3], 0, H - 1);
    if (r[2] <= r[0] || r[3] <= r[1]) continue;
    load_input(img, W, H, ch, r, &mnp_tensors[0], a + mnp_tensors[0].offset, &sx, &sy);
    run(mnp_ops, MNP_N_OPS, mnp_tensors, a);
    const ee_tensor_t *ts = &mnp_tensors[MNP_SCORE], *tb = &mnp_tensors[MNP_BOX], *tl = &mnp_tensors[MNP_LANDMARK];
    const int8_t *s = a + ts->offset, *bx = a + tb->offset, *lm = a + tl->offset;
    /* ESP-DL reports the larger of the two softmax outputs without checking which class won.
     * Here class 0 (not a face) is rejected, so false alarms from stage 1 are dropped. */
    if (s[1] <= s[0]) continue;
    cand_t c;
    c.score = 1.f / (1.f + expf(dq(s[0], ts->exponent) - dq(s[1], ts->exponent)));
    for (int j = 0; j < 4; j++) {
      const int hi = j & 1 ? H - 1 : W - 1;
      c.box[j] = clampi((int)((48 * dq(bx[j], tb->exponent) + (j > 1 ? 48 : 0)) * (j & 1 ? sy : sx) + r[j & 1]), 0, hi);
    }
    for (int j = 0; j < 10; j++)
      c.kp[j] = clampi((int)(48 * dq(lm[j], tl->exponent) * (j & 1 ? sy : sx) + r[j & 1]), 0, j & 1 ? H - 1 : W - 1);
    const int area = (c.box[2] - c.box[0]) * (c.box[3] - c.box[1]);
    if (area > best_area) best_area = area, best = c;
  }
  if (!best_area) return 0;
  face->score = best.score;
  for (int j = 0; j < 4; j++) face->box[j] = best.box[j];
  for (int j = 0; j < 2; j++) {
    face->left_eye[j] = best.kp[j];
    face->left_mouth[j] = best.kp[2 + j];
    face->nose[j] = best.kp[4 + j];
    face->right_eye[j] = best.kp[6 + j];
    face->right_mouth[j] = best.kp[8 + j];
  }
  return 1;
}

static int gray_at(const uint8_t *img, int W, int H, int ch, int x, int y) {
  const uint8_t *p = img + ((size_t)clampi(y, 0, H - 1) * W + clampi(x, 0, W - 1)) * ch;
  int r, g, b;
  get_rgb(p, ch, &r, &g, &b);
  return (77 * r + 150 * g + 29 * b) >> 8;
}

void ee_crop_eye(const uint8_t *img, int W, int H, int ch, const ee_face_t *f, int which, float ratio, uint8_t *out,
                 int n) {
  const int32_t *e = which ? f->right_eye : f->left_eye;
  const int dx = f->right_eye[0] - f->left_eye[0], dy = f->right_eye[1] - f->left_eye[1];
  int side = (int)(sqrtf((float)(dx * dx + dy * dy)) * ratio + 0.5f);
  if (side < 4) side = 4;
  /* integer bilinear (8 fractional bits), so the PC and the ESP32 give identical pixels */
  const int32_t step = (side << 8) / n, x0 = (e[0] << 8) - (side << 7) + step / 2, y0 = (e[1] << 8) - (side << 7) + step / 2;
  for (int y = 0; y < n; y++) {
    const int32_t fy = y0 + y * step;
    const int iy = fy >> 8, wy = fy & 255;
    for (int x = 0; x < n; x++) {
      const int32_t fx = x0 + x * step;
      const int ix = fx >> 8, wx = fx & 255;
      const int t = gray_at(img, W, H, ch, ix, iy) * (256 - wx) + gray_at(img, W, H, ch, ix + 1, iy) * wx;
      const int b = gray_at(img, W, H, ch, ix, iy + 1) * (256 - wx) + gray_at(img, W, H, ch, ix + 1, iy + 1) * wx;
      *out++ = (uint8_t)((t * (256 - wy) + b * wy + 32768) >> 16);
    }
  }
}
