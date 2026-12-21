/*
 * Stage 2: ESP32-S3 Hardware Verification Sketch
 * Tests:
 *   1. INMP441 I2S MEMS Microphone (16 kHz, 32-bit -> 16-bit PCM, RMS dB)
 *   2. SSD1306 128x64 I2C OLED (GPIO 8 SDA, GPIO 9 SCL)
 *   3. Buzzer (GPIO 10)
 *
 * Arduino IDE Board Settings (ESP32-S3):
 *   - Board: "ESP32S3 Dev Module"
 *   - USB CDC On Boot: "Enabled" (if using the native USB port for Serial)
 *   - Flash Size / PSRAM: Match your module (e.g., 8MB/16MB, OPI PSRAM if N8R8/N16R8)
 *
 * Required Arduino Libraries (Library Manager):
 *   - Adafruit SSD1306
 *   - Adafruit GFX Library
 */

#include <Arduino.h>
#include <Wire.h>
#include <driver/i2s.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <math.h>

// ---------------- PIN DEFINITIONS (ESP32-S3 SAFE) ----------------
#define I2S_SCK_PIN   4
#define I2S_WS_PIN    5
#define I2S_SD_PIN    6

#define OLED_SDA_PIN  8
#define OLED_SCL_PIN  9

#define BUZZER_PIN    10

// ---------------- AUDIO & DISPLAY CONFIG ----------------
#define SAMPLE_RATE   16000
#define I2S_PORT      I2S_NUM_0
#define BLOCK_SAMPLES 512

#define SCREEN_WIDTH  128
#define SCREEN_HEIGHT 64
#define OLED_ADDR     0x3C  // Try 0x3D if OLED stays blank

Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);
static int32_t i2s_raw_buf[BLOCK_SAMPLES];
static int16_t pcm_buf[BLOCK_SAMPLES];

void setup_i2s() {
  const i2s_config_t i2s_config = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 4,
    .dma_buf_len = BLOCK_SAMPLES,
    .use_apll = false,
    .tx_desc_auto_clear = false,
    .fixed_mclk = 0
  };

  const i2s_pin_config_t pin_config = {
    .bck_io_num = I2S_SCK_PIN,
    .ws_io_num = I2S_WS_PIN,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num = I2S_SD_PIN
  };

  esp_err_t err = i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL);
  if (err != ESP_OK) {
    Serial.printf("ERROR: i2s_driver_install failed (%d)\n", err);
    while (true) delay(1000);
  }
  err = i2s_set_pin(I2S_PORT, &pin_config);
  if (err != ESP_OK) {
    Serial.printf("ERROR: i2s_set_pin failed (%d)\n", err);
    while (true) delay(1000);
  }
  i2s_zero_dma_buffer(I2S_PORT);
}

void beep_test() {
  digitalWrite(BUZZER_PIN, HIGH);
  delay(120);
  digitalWrite(BUZZER_PIN, LOW);
}

void setup() {
  Serial.begin(115200);
  delay(800);
  Serial.println("\n=== ESP32-S3 Acoustic Fault Detection: Hardware Test ===");

  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);

  Wire.begin(OLED_SDA_PIN, OLED_SCL_PIN);
  if (!display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR)) {
    Serial.println("WARNING: SSD1306 OLED not found at 0x3C (check wiring or try 0x3D).");
  } else {
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(0, 0);
    display.println("ESP32-S3 Hardware OK");
    display.println("Testing INMP441...");
    display.display();
  }

  beep_test();
  setup_i2s();
  Serial.println("I2S initialized at 16000 Hz. Speak or run fan near INMP441.");
}

void loop() {
  size_t bytes_read = 0;
  esp_err_t err = i2s_read(I2S_PORT, i2s_raw_buf, sizeof(i2s_raw_buf), &bytes_read, portMAX_DELAY);
  if (err != ESP_OK || bytes_read == 0) {
    Serial.println("I2S read error.");
    return;
  }

  int n = bytes_read / sizeof(int32_t);
  double sum_sq = 0.0;
  int32_t peak = 0;

  // INMP441 outputs 24-bit signed audio MSB-aligned in 32-bit I2S word
  for (int i = 0; i < n; i++) {
    int16_t s = (int16_t)(i2s_raw_buf[i] >> 14);
    pcm_buf[i] = s;
    int32_t a = abs((int32_t)s);
    if (a > peak) peak = a;
    sum_sq += (double)s * (double)s;
  }

  double rms = sqrt(sum_sq / n);
  double dbfs = 20.0 * log10((rms + 1.0) / 32768.0);

  Serial.printf("Samples=%d | RMS=%.1f | Peak=%ld | dBFS=%.1f\n", n, rms, (long)peak, dbfs);

  display.clearDisplay();
  display.setCursor(0, 0);
  display.setTextSize(1);
  display.println("ESP32-S3 + INMP441");
  display.printf("RMS : %.1f\n", rms);
  display.printf("Peak: %ld\n", (long)peak);
  display.printf("dBFS: %.1f dB\n", dbfs);
  display.display();

  delay(200);
}
