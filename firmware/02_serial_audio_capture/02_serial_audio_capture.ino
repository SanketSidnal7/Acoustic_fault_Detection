/*
 * Stage 3: ESP32-S3 Serial Audio Capture for Real Motor Dataset Collection
 *
 * Captures 16 kHz mono 16-bit PCM from INMP441 (GPIO 4/5/6) and streams raw
 * little-endian int16 frames over USB Serial at 921600 baud to src/record_esp32_serial.py.
 *
 * Arduino IDE Settings:
 *   - Board: "ESP32S3 Dev Module"
 *   - USB CDC On Boot: "Enabled"
 */

#include <Arduino.h>
#include <driver/i2s.h>

#define I2S_SCK_PIN   4
#define I2S_WS_PIN    5
#define I2S_SD_PIN    6
#define I2S_PORT      I2S_NUM_0
#define SAMPLE_RATE   16000
#define BLOCK_SAMPLES 512

static int32_t i2s_raw[BLOCK_SAMPLES];
static int16_t pcm_out[BLOCK_SAMPLES];

void setup() {
  Serial.begin(921600);
  delay(500);

  const i2s_config_t cfg = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 6,
    .dma_buf_len = BLOCK_SAMPLES,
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

void loop() {
  size_t bytes_read = 0;
  if (i2s_read(I2S_PORT, i2s_raw, sizeof(i2s_raw), &bytes_read, portMAX_DELAY) != ESP_OK) {
    return;
  }
  int n = bytes_read / sizeof(int32_t);
  for (int i = 0; i < n; i++) {
    pcm_out[i] = (int16_t)(i2s_raw[i] >> 14);
  }
  Serial.write((const uint8_t*)pcm_out, n * sizeof(int16_t));
}
