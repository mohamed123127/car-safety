#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define EYE_OPEN_THRESHOLD 3.0f /* as in the notebook: mean score of both eyes above this = open */

/* Runs the eye model on one 32x32 gray eye. A higher score means more open. */
float eye_score(const uint8_t *eye);

#ifdef __cplusplus
}
#endif
