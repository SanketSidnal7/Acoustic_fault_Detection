#pragma once
/*
 * Self-contained TinyESP32CNN inference engine for ESP32-S3.
 * Uses BatchNorm-folded INT8 weights (dequantized per-weight during MAC)
 * with only ~12 KB of static activation buffers.
 */

#include <math.h>
#include <stdint.h>
#include "model_weights.h"

namespace tiny_cnn {

static float buf_a[2048];  // max needed: 8 * 16 * 16 = 2048 (also holds 24 * 8 * 8 = 1536)
static float buf_b[1024];  // 16 * 8 * 8 = 1024

inline void conv2d_3x3_relu(
    const float* in, int c_in, int h, int w,
    const int8_t* w_q, float w_scale, const float* bias,
    float* out, int c_out) {
  const int hw = h * w;
  for (int oc = 0; oc < c_out; oc++) {
    const float b_val = bias[oc];
    const int8_t* w_oc = w_q + oc * c_in * 9;
    float* out_oc = out + oc * hw;
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        float acc = b_val;
        for (int ic = 0; ic < c_in; ic++) {
          const float* in_ic = in + ic * hw;
          const int8_t* k = w_oc + ic * 9;
          for (int ky = -1; ky <= 1; ky++) {
            const int iy = y + ky;
            if (iy < 0 || iy >= h) continue;
            const int row_off = iy * w;
            const int k_row = (ky + 1) * 3;
            for (int kx = -1; kx <= 1; kx++) {
              const int ix = x + kx;
              if (ix < 0 || ix >= w) continue;
              acc += in_ic[row_off + ix] * ((float)k[k_row + (kx + 1)] * w_scale);
            }
          }
        }
        out_oc[y * w + x] = (acc > 0.0f) ? acc : 0.0f;
      }
    }
  }
}

inline void conv2d_3x3_relu_pool2(
    const float* in, int c_in, int h, int w,
    const int8_t* w_q, float w_scale, const float* bias,
    float* out, int c_out) {
  // Fused Conv2d + ReLU + MaxPool2d(2) directly into out[c_out, h/2, w/2]
  const int h2 = h / 2;
  const int w2 = w / 2;
  const int hw = h * w;
  const int hw2 = h2 * w2;

  for (int oc = 0; oc < c_out; oc++) {
    const float b_val = bias[oc];
    const int8_t* w_oc = w_q + oc * c_in * 9;
    float* out_oc = out + oc * hw2;

    for (int py = 0; py < h2; py++) {
      for (int px = 0; px < w2; px++) {
        float max_v = 0.0f;
        for (int dy = 0; dy < 2; dy++) {
          const int y = py * 2 + dy;
          for (int dx = 0; dx < 2; dx++) {
            const int x = px * 2 + dx;
            float acc = b_val;
            for (int ic = 0; ic < c_in; ic++) {
              const float* in_ic = in + ic * hw;
              const int8_t* k = w_oc + ic * 9;
              for (int ky = -1; ky <= 1; ky++) {
                const int iy = y + ky;
                if (iy < 0 || iy >= h) continue;
                const int row_off = iy * w;
                const int k_row = (ky + 1) * 3;
                for (int kx = -1; kx <= 1; kx++) {
                  const int ix = x + kx;
                  if (ix < 0 || ix >= w) continue;
                  acc += in_ic[row_off + ix] * ((float)k[k_row + (kx + 1)] * w_scale);
                }
              }
            }
            if (acc > max_v) max_v = acc;  // ReLU + MaxPool fused
          }
        }
        out_oc[py * w2 + px] = max_v;
      }
    }
  }
}

// Input: normalized [32][32] spectrogram (row-major: mel * 32 + frame)
// Returns: probability of ABNORMAL class in [0.0, 1.0]
inline float predict_abnormal_prob(const float* spec_32x32) {
  // Layer 1: [1, 32, 32] -> [8, 16, 16] into buf_a
  conv2d_3x3_relu_pool2(spec_32x32, 1, 32, 32, CONV1_W, CONV1_W_SCALE, CONV1_B, buf_a, 8);

  // Layer 2: [8, 16, 16] -> [16, 8, 8] into buf_b
  conv2d_3x3_relu_pool2(buf_a, 8, 16, 16, CONV2_W, CONV2_W_SCALE, CONV2_B, buf_b, 16);

  // Layer 3: [16, 8, 8] -> [24, 8, 8] into buf_a
  conv2d_3x3_relu(buf_b, 16, 8, 8, CONV3_W, CONV3_W_SCALE, CONV3_B, buf_a, 24);

  // Global Average Pooling over 8x8 = 64 elements
  float gap[24];
  for (int c = 0; c < 24; c++) {
    float s = 0.0f;
    const float* ch = buf_a + c * 64;
    for (int i = 0; i < 64; i++) s += ch[i];
    gap[c] = s * (1.0f / 64.0f);
  }

  // Linear(24 -> 2)
  float logits[2] = {FC_B[0], FC_B[1]};
  for (int o = 0; o < 2; o++) {
    const int8_t* w_row = FC_W + o * 24;
    for (int i = 0; i < 24; i++) {
      logits[o] += gap[i] * ((float)w_row[i] * FC_W_SCALE);
    }
  }

  // Softmax
  const float m = (logits[0] > logits[1]) ? logits[0] : logits[1];
  const float e0 = expf(logits[0] - m);
  const float e1 = expf(logits[1] - m);
  return e1 / (e0 + e1);
}

}  // namespace tiny_cnn
