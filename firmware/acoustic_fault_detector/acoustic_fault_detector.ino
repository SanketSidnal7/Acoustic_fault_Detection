/*
 * Edge-AI Acoustic Fault Detection — Complete ESP32-S3 Deployment Firmware
 *
 * Pipeline:
 *   1. INMP441 I2S DMA capture @ 16 kHz (512 samples = 32 ms per frame)
 *   2. Hann window + 512-pt FFT (arduinoFFT) + 32-band Log-Mel filterbank
 *   3. 32x32 circular Mel spectrogram ring buffer (~1.024 s context)
 *   4. TinyESP32CNN (BN-folded INT8 weights) inference every 0.5 s (16 frames)
 *   5. 2-window hysteresis -> SSD1306 OLED status + Buzzer alert + Serial logs
 *
 * Arduino IDE Board Settings:
 *   - Board: "ESP32S3 Dev Module"
 *   - USB CDC On Boot: "Enabled"
 *
 * Required Arduino Libraries (Library Manager):
 *   - arduinoFFT (v2.x by Enrique Condes)
 *   - Adafruit SSD1306
 *   - Adafruit GFX Library
 */

#include <Arduino.h>
#include <Wire.h>
#include <driver/i2s.h>
#include <arduinoFFT.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <math.h>

#include "mel_config.h"
#include "model_weights.h"
#include "tiny_cnn_inference.h"

// ---------------- PIN DEFINITIONS (ESP32-S3 SAFE) ----------------
#define I2S_SCK_PIN   4
#define I2S_WS_PIN    5
#define I2S_SD_PIN    6
#define OLED_SDA_PIN  8
#define OLED_SCL_PIN  9
#define BUZZER_PIN    10

#define I2S_PORT      I2S_NUM_0
#define OLED_ADDR     0x3C

// Inference cadence & alert hysteresis
#define INFER_EVERY_N_FRAMES 16     // every ~0.512 s
#define ABNORMAL_THRESHOLD   0.50f
#define ALERT_STREAK_REQ     2      // 2 consecutive abnormal windows trigger buzzer

Adafruit_SSD1306 display(128, 64, &Wire, -1);

// FFT buffers (512-pt)
static double vReal[ESP_N_FFT];
static double vImag[ESP_N_FFT];
ArduinoFFT<double> FFT = ArduinoFFT<double>(vReal, vImag, ESP_N_FFT, ESP_SAMPLE_RATE);

// I2S DMA raw buffer
static int32_t i2s_raw[ESP_N_FFT];

// Circular spectrogram [ESP_N_MELS][ESP_N_FRAMES] and ordered model input
static float mel_ring[ESP_N_MELS][ESP_N_FRAMES];
static float model_input[ESP_N_MELS * ESP_N_FRAMES];

static int ring_col = 0;
static int total_frames = 0;
static int abnormal_streak = 0;
static bool oled_ok = false;

void setup_i2s() {
  const i2s_config_t cfg = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = ESP_SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 6,
    .dma_buf_len = ESP_N_FFT,
    .use_apll = false,
    .tx_desc_auto_clear = false,
    .fixed_mclk = 0
  };
  const i2s_pin_config_t pins = {
    .bck_io_num = I2S_SCK_PIN,
    .ws_io_num = I2S_WS_PIN,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num = I2S_SD_PIN
  };
  i2s_driver_install(I2S_PORT, &cfg, 0, NULL);
  i2s_set_pin(I2S_PORT, &pins);
  i2s_zero_dma_buffer(I2S_PORT);
}

void compute_mel_frame(int target_col) {
  // Power spectrum for bins 0..256 and sparse 32-band Mel filterbank
  static float power[ESP_N_BINS];
  for (int b = 0; b < ESP_N_BINS; b++) {
    const float re = (float)vReal[b];
    const float im = (float)vImag[b];
    power[b] = re * re + im * im;
  }

  int w_idx = 0;
  for (int m = 0; m < ESP_N_MELS; m++) {
    const uint16_t start_b = MEL_BIN_START[m];
    const uint16_t len_b = MEL_BIN_LEN[m];
    float energy = 0.0f;
    for (uint16_t k = 0; k < len_b; k++) {
      energy += power[start_b + k] * MEL_WEIGHTS[w_idx++];
    }
    if (energy < 1e-6f) energy = 1e-6f;
    const float log_mel = log10f(energy);
    mel_ring[m][target_col] = (log_mel - MEL_NORM_MEAN[m]) * MEL_NORM_INV_STD[m];
  }
}

void update_oled(bool fault, float prob, uint32_t dsp_ms, uint32_t inf_ms) {
  if (!oled_ok) return;
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);

  display.setTextSize(2);
  display.setCursor(0, 0);
  display.println(fault ? "FAULT!" : "NORMAL");

  display.setTextSize(1);
  display.setCursor(0, 24);
  display.printf("Abn Prob : %.1f%%\n", prob * 100.0f);
  display.printf("DSP/Infer: %lu / %lu ms\n", (unsigned long)dsp_ms, (unsigned long)inf_ms);
  display.printf("Free Heap: %lu KB\n", (unsigned long)(ESP.getFreeHeap() / 1024));

  // Simple bar gauge
  int bar_w = (int)(prob * 124.0f);
  if (bar_w < 0) bar_w = 0;
  if (bar_w > 124) bar_w = 124;
  display.drawRect(0, 54, 128, 10, SSD1306_WHITE);
  display.fillRect(2, 56, bar_w, 6, SSD1306_WHITE);
  display.display();
}

void setup() {
  Serial.begin(115200);
  delay(600);
  Serial.println("\n=== ESP32-S3 Edge-AI Acoustic Fault Detector ===");
  Serial.printf("Model params: %d | Free heap: %lu KB\n",
                TINY_CNN_PARAMS, (unsigned long)(ESP.getFreeHeap() / 1024));

  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);

  Wire.begin(OLED_SDA_PIN, OLED_SCL_PIN);
  oled_ok = display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
  if (oled_ok) {
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(0, 0);
    display.println("Edge-AI Acoustic");
    display.println("Fault Detector");
    display.println("Warming up 1s...");
    display.display();
  }

  setup_i2s();
}

void loop() {
  size_t bytes_read = 0;
  if (i2s_read(I2S_PORT, i2s_raw, sizeof(i2s_raw), &bytes_read, portMAX_DELAY) != ESP_OK) {
    return;
  }
  if (bytes_read != sizeof(i2s_raw)) return;

  uint32_t t0 = millis();

  // Convert 24-bit I2S MSB-aligned to normalized float [-1, 1] and apply Hann window
  for (int i = 0; i < ESP_N_FFT; i++) {
    const float sample = (float)(i2s_raw[i] >> 8) / 8388608.0f;
    vReal[i] = (double)(sample * HANN_WINDOW[i]);
    vImag[i] = 0.0;
  }

  FFT.compute(FFTDirection::Forward);
  compute_mel_frame(ring_col);

  uint32_t dsp_ms = millis() - t0;

  ring_col = (ring_col + 1) % ESP_N_FRAMES;
  total_frames++;

  if (total_frames >= ESP_N_FRAMES && (total_frames % INFER_EVERY_N_FRAMES == 0)) {
    // Unroll circular buffer into chronological [32][32] order
    for (int m = 0; m < ESP_N_MELS; m++) {
      for (int t = 0; t < ESP_N_FRAMES; t++) {
        int src_col = (ring_col + t) % ESP_N_FRAMES;
        model_input[m * ESP_N_FRAMES + t] = mel_ring[m][src_col];
      }
    }

    uint32_t ti = millis();
    float prob_abn = tiny_cnn::predict_abnormal_prob(model_input);
    uint32_t inf_ms = millis() - ti;

    if (prob_abn >= ABNORMAL_THRESHOLD) {
      abnormal_streak++;
    } else {
      abnormal_streak = 0;
    }

    bool fault_active = (abnormal_streak >= ALERT_STREAK_REQ);
    digitalWrite(BUZZER_PIN, fault_active ? HIGH : LOW);
    update_oled(fault_active, prob_abn, dsp_ms, inf_ms);

    Serial.printf("prob_abn=%.4f | status=%s | dsp=%lums | infer=%lums | heap=%luKB\n",
                  prob_abn,
                  fault_active ? "FAULT" : "NORMAL",
                  (unsigned long)dsp_ms,
                  (unsigned long)inf_ms,
                  (unsigned long)(ESP.getFreeHeap() / 1024));
  }
}
