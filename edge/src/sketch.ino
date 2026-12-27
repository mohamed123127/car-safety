#include <Arduino.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include <DHTesp.h>
#include <esp_timer.h>
#include <math.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <WebServer.h>
#include <PubSubClient.h>
#include "mqtt_ca.h"
#include "tiny-model/crop.h"
#include "tiny-model/eye_extractor.h"
#include "tiny-model/eye_state.h"

// Pin mapping
static const uint8_t PIN_DHT        = 4;   // fog (humidity)
static const uint8_t PIN_LDR        = 1;  // lighting, ADC1
static const uint8_t PIN_SPEED_POT  = 2;  // speed knob, ADC1
static const uint8_t PIN_RAIN_SW    = 5;  // rain (boolean)
static const uint8_t PIN_LIGHTS_SW  = 14;  // headlights ON/OFF
static const uint8_t PIN_SLEEP_BTN  = 6;  // driver asleep (interrupt)
static const uint8_t PIN_LED_RED    = 18;
static const uint8_t PIN_LED_YELLOW = 15;
static const uint8_t PIN_LED_GREEN  = 7;
static const uint8_t PIN_BUZZER     = 10;
static const uint8_t PIN_GPS_RX     = 16;  // ESP32 RX2 <- GPS TX
static const uint8_t PIN_GPS_TX     = 17;  // ESP32 TX2 -> GPS RX
static const uint8_t PIN_LCD_SDA    = 8;
static const uint8_t PIN_LCD_SCL    = 9;

//  Rules (easy to tune) 
#define USE_GPS_SPEED 0                      // 0 = potentiometer, 1 = GPS speed

static const uint16_t ROAD_SPEED_LIMIT_KMH   = 80;
static const uint8_t  SPEED_DROP_KMH[4]      = {0, 10, 20, 40};
static const uint8_t  LEVEL_RAIN_OR_FOG      = 1;
static const uint8_t  LEVEL_RAIN_AND_FOG     = 3;
static const bool     RAIN_AND_FOG_IS_DANGER = true;   // spec: rain + fog is degree 2

static const uint16_t WARNING_MARGIN_KMH     = 5;      // yellow above limit + 5
static const uint16_t DANGER_OVER_PERCENT    = 30;     // red above limit + 30 %

static const float    NIGHT_LUX              = 50.0f;
static const float    FOG_HUMIDITY_PERCENT   = 95.0f;

static const uint32_t NIGHT_LIGHTS_WARNING_MS = 30000; // yellow after 30 s
static const uint32_t NIGHT_LIGHTS_DANGER_MS  = 60000; // red + buzzer after 30 s more

static const uint16_t SPEED_POT_MAX_KMH      = 200;
static const uint16_t BUZZER_HZ              = 2000;

//  Task periods 
static const uint32_t SENSOR_TICK_MS        = 100;   // ReadSensor wake-up
static const uint32_t SPEED_PERIOD_MS       = 500;   // speed
static const uint32_t ENV_PERIOD_MS         = 2000;  // light, fog, rain, headlights
static const uint32_t TINY_MODEL_POLL_MS    = 20;    // edge model: wait for the next photo
static const uint32_t BIG_MODEL_PERIOD_MS   = 2000;  // fog/cloud model (slow)
static const uint32_t BIG_MODEL_LATENCY_MS  = 300;   // simulated network delay
static const uint32_t ANALYZE_TIMEOUT_MS    = 250;   // re-evaluate at least this often
static const uint32_t DISPLAY_REFRESH_MS    = 1000;  // also refreshed after each alert
static const uint32_t SLEEP_DEBOUNCE_MS     = 250;

//  Tiny model (driver eyes), photos arrive over WiFi: POST /frame 
#define WIFI_SSID     "Wokwi-GUEST"   // on a real board, put your network here
#define WIFI_PASSWORD ""
// Local Docker broker. Use its LAN DNS name or IP on a physical board.
#define MQTT_HOST "mqtt.local"
#define MQTT_PORT 8883
#define MQTT_TELEMETRY_TOPIC "m2i2a/driver-monitor/edge/telemetry"
#define MQTT_RESULT_TOPIC "driver-safety/fog/prediction"
static const size_t   MAX_IMAGE_BYTES    = 512 * 1024;
static const int      SLEEP_AFTER_FRAMES = 3;      // closed eyes in this many photos in a row = asleep
static const long long MAX_GAP_MS        = 10000;  // a longer hole between photos restarts the count

//  Types 
enum AlertLevel : uint8_t { ALERT_SAFE = 0, ALERT_WARNING = 1, ALERT_DANGER = 2 };

enum Reason : uint8_t {
  R_SAFE = 0,
  R_SPEED,            
  R_LIGHTS_OFF_NIGHT, 
  R_WEATHER,     
  R_SLEEP,            
  R_OVERSPEED,        
  R_LIGHTS_OFF_LONG,  
  R_RAIN_AND_FOG     
};

struct SensorData {
  uint32_t sequence;
  uint16_t speedKmh;
  float    lux;
  bool     night;
  float    humidity;
  bool     fog;
  bool     rain;
  bool     headlightsOn;
};

struct ModelState {
  bool     tinySleepy;
  uint32_t tinyUs;
  bool     bigSleepy;
  bool     bigValid;
  uint32_t bigMs;
};

struct Decision {
  SensorData s;
  bool       driverSleepy;
  uint8_t    speedLevel;
  uint16_t   limitKmh;
  bool       lightsRequired;
  uint32_t   nightLightsOffMs;
  AlertLevel level;
  Reason     reason;
};

struct BigModelResult {
  bool ok;
  bool sleepy;
};

// Globals
LiquidCrystal_I2C lcd(0x27, 20, 4);
DHTesp dht;
HardwareSerial GPS(2);

QueueHandle_t     sensorQueue   = nullptr;  
SemaphoreHandle_t alertSem      = nullptr;  
SemaphoreHandle_t modelMutex    = nullptr;
SemaphoreHandle_t decisionMutex = nullptr;
TaskHandle_t      displayTaskHandle = nullptr;

ModelState g_model = {};
Decision   g_decision = {};
bool       g_haveDecision = false;
AlertLevel g_appliedLevel = ALERT_SAFE;     // what the Alert task actually output
Reason     g_appliedReason = R_SAFE;

volatile bool g_sleepButtonActive = false;  // toggled by the SLEEP interrupt

// GPS
float g_gpsSpeedKmh = 0.0f;
bool  g_gpsFix = false;

// Helpers
static uint32_t elapsedUs(uint64_t startUs) {
  return (uint32_t)(esp_timer_get_time() - startUs);
}

static const char* levelText(AlertLevel l) {
  switch (l) {
    case ALERT_DANGER:  return "DANGER";
    case ALERT_WARNING: return "WARNING";
    default:            return "SAFE";
  }
}

static const char* reasonText(Reason r) {
  switch (r) {
    case R_SLEEP:            return "DANGER: DRIVER SLEEP";
    case R_OVERSPEED:        return "DANGER: SLOW DOWN!";
    case R_LIGHTS_OFF_LONG:  return "DANGER: LIGHTS OFF!";
    case R_RAIN_AND_FOG:     return "DANGER: RAIN + FOG";
    case R_SPEED:            return "WARNING: SLOW DOWN";
    case R_LIGHTS_OFF_NIGHT: return "WARNING: LIGHTS OFF";
    case R_WEATHER:          return "WARNING: BE CAREFUL";
    default:                 return "SAFE - DRIVE WELL";
  }
}

// Interrupt
void IRAM_ATTR sleepButtonIsr() {
  static TickType_t lastTick = 0;
  TickType_t now = xTaskGetTickCountFromISR();
  if ((TickType_t)(now - lastTick) < pdMS_TO_TICKS(SLEEP_DEBOUNCE_MS)) return;
  lastTick = now;

  g_sleepButtonActive = !g_sleepButtonActive;

  BaseType_t woken = pdFALSE;
  xSemaphoreGiveFromISR(alertSem, &woken);
  if (woken == pdTRUE) portYIELD_FROM_ISR();
}

// Sensor functions 

//check the gps sensor returned value and get the speed value from it in RMC and convert it to km/h
// gps sensor return example $GPRMC,123519,A,4807.038,N,01131.000,E,10.5,084.4,230394,003.1,W*6A
static bool parseRmcSpeed(const char* line, float &kmh) {
  if (strlen(line) < 6 || line[0] != '$' || strncmp(line + 3, "RMC", 3) != 0) return false;
  char status = 0;
  const char* speedField = nullptr;
  int field = 0;
  for (const char* p = line; *p && *p != '*'; ++p) {
    if (*p == ',') {
      ++field;
      if (field == 2) status = p[1];
      if (field == 7) speedField = p + 1;
    }
  }
  if (status != 'A' || speedField == nullptr || *speedField == ',') return false;
  kmh = (float)atof(speedField) * 1.852f;   // knots -> km/h
  return true;
}

static void pollGps() {
  static char line[100];
  static uint8_t len = 0;
  while (GPS.available()) {
    char c = (char)GPS.read();
    if (c == '\n') {
      line[len] = '\0';
      float kmh;
      if (parseRmcSpeed(line, kmh)) {
        g_gpsSpeedKmh = kmh;
        g_gpsFix = true;
      }
      len = 0;
    } else if (c != '\r') {
      if (len < sizeof(line) - 1) line[len++] = c;
      else len = 0;  // line too long, drop it
    }
  }
}

uint16_t readSpeedSensor() {
#if USE_GPS_SPEED
  return g_gpsFix ? (uint16_t)lroundf(g_gpsSpeedKmh) : 0;
#else
  int raw = analogRead(PIN_SPEED_POT);
  return (uint16_t)map(raw, 0, 4095, 0, SPEED_POT_MAX_KMH);
#endif
}

float readLightingSensorLux() {
  const float GAMMA = 0.7f;
  const float RL10  = 50.0f;
  int raw = analogRead(PIN_LDR);
  float voltage = raw / 4095.0f * 3.3f;
  if (voltage >= 3.29f) return 0.0f;                 // fully dark
  float resistance = 2000.0f * voltage / (1.0f - voltage / 3.3f);
  if (resistance <= 1.0f) return 100000.0f;          // very bright
  return powf(RL10 * 1e3f * powf(10.0f, GAMMA) / resistance, 1.0f / GAMMA);
}

// read humidity and check if it's above the humedity value we set it
bool readFogSensor(float &humidity) {
  TempAndHumidity th = dht.getTempAndHumidity();
  if (dht.getStatus() == DHTesp::ERROR_NONE) humidity = th.humidity;
  return humidity >= FOG_HUMIDITY_PERCENT;           // keeps the last good value on error
}

bool readRainSensor()       { return digitalRead(PIN_RAIN_SW) == HIGH; }
bool readHeadlightsSwitch() { return digitalRead(PIN_LIGHTS_SW) == HIGH; }


// Tiny model: crop the eyes of a photo and decide if the driver sleeps.
// Only tinyModelTask uses the variables below.
static WebServer server(80);
static WiFiClientSecure mqttNetwork;
static PubSubClient mqttClient(mqttNetwork);
static bool g_fogDanger = false;
static void    *g_arena = nullptr;       // working memory of the face detector
static uint8_t *g_image = nullptr;       // the received JPG
static size_t   g_imageLen = 0;
static bool     g_imageTooBig = false;
static bool     g_driverAsleep = false;
static int      g_closedCount = 0;
static uint32_t g_lastFrameMs = 0;

static void publishTiny(bool sleepy, uint32_t us) {
  xSemaphoreTake(modelMutex, portMAX_DELAY);
  g_model.tinySleepy = sleepy;
  g_model.tinyUs = us;
  xSemaphoreGive(modelMutex);
}

// Collects the body of the request, piece by piece
static void receiveImage() {
  HTTPRaw &raw = server.raw();
  if (raw.status == RAW_START) {
    g_imageLen = 0;
    g_imageTooBig = false;
  } else if (raw.status == RAW_WRITE) {
    if (g_imageLen + raw.currentSize > MAX_IMAGE_BYTES) g_imageTooBig = true;
    else {
      memcpy(g_image + g_imageLen, raw.buf, raw.currentSize);
      g_imageLen += raw.currentSize;
    }
  } else if (raw.status == RAW_ABORTED) {
    g_imageLen = 0;
  }
}

// One photo: crop the eyes, run the model, update the sleep state.
// Headers: X-Time = capture time in ms, X-Name = label, X-Detect: 1 = search the face again
static void handleFrame() {
  static long long lastT = -1;
  static uint32_t number = 0;

  if (g_imageTooBig) { server.send(413, "text/plain", "image too big\n"); return; }
  const long long t = server.hasHeader("X-Time") ? atoll(server.header("X-Time").c_str()) : (long long)millis();
  String name = server.hasHeader("X-Name") ? server.header("X-Name") : String("frame");
  name.replace(",", "_");
  name.replace("\n", "_");

  const uint64_t start = esp_timer_get_time();
  FrameResult r;
  const bool ok = g_imageLen && analyze_jpeg(g_image, g_imageLen, g_arena, server.header("X-Detect") == "1", &r);
  g_imageLen = 0;
  if (!ok) { server.send(400, "text/plain", "cannot read this image (baseline JPG only)\n"); return; }
  const uint32_t us = elapsedUs(start);

  if (lastT < 0 || t < lastT || t - lastT > MAX_GAP_MS) {
    g_closedCount = 0;
    g_driverAsleep = false;
  }
  lastT = t;

  const char *state = "NO_FACE";
  if (!r.face) {
    g_closedCount = 0;  // a lost face does not stop an alarm that is sounding
  } else if ((r.left + r.right) / 2 > EYE_OPEN_THRESHOLD) {
    g_closedCount = 0;
    g_driverAsleep = false;
    state = "AWAKE";
  } else {
    if (++g_closedCount >= SLEEP_AFTER_FRAMES) g_driverAsleep = true;
    state = g_closedCount >= SLEEP_AFTER_FRAMES ? "SLEEPY" : "EYES_CLOSED";
  }
  g_lastFrameMs = millis();
  publishTiny(g_driverAsleep, us);

  char line[200];
  snprintf(line, sizeof(line), "%lu,%.60s,%lld,%s,%.2f,%.2f,%d,%d,%d\n", (unsigned long)++number, name.c_str(), t,
           state, r.left, r.right, g_closedCount, r.searched ? 1 : 0, r.ms);
  Serial.printf("[TINY] %s", line);
  server.send(200, "text/plain", line);
}

static bool tinyModelBegin() {
  if (!psramFound()) { Serial.println("[TINY] No PSRAM: check diagram.json and platformio.ini"); return false; }
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  for (int i = 0; WiFi.status() != WL_CONNECTED; i++) {
    if (i == 150) { Serial.println("[TINY] WiFi did not connect"); return false; }  // 30 s
    vTaskDelay(pdMS_TO_TICKS(200));
  }
  // Faster in internal RAM. Taken after WiFi, which needs internal RAM too.
  g_arena = heap_caps_malloc(ee_arena_size(), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!g_arena) g_arena = ps_malloc(ee_arena_size());
  g_image = (uint8_t *)ps_malloc(MAX_IMAGE_BYTES);
  if (!g_arena || !g_image) { Serial.println("[TINY] Not enough memory"); return false; }

  static const char *headers[] = {"X-Time", "X-Name", "X-Detect"};
  server.collectHeaders(headers, 3);
  server.on("/frame", HTTP_POST, handleFrame, receiveImage);
  server.begin();
  Serial.printf("[TINY] ready: http://%s/frame (in Wokwi: http://localhost:8180/frame)\n",
                WiFi.localIP().toString().c_str());
  return true;
}

BigModelResult bigModelPredict() {
  BigModelResult r;
  r.ok = true;
  r.sleepy = g_fogDanger;
  return r;
}

static void fogResultCallback(char *topic, uint8_t *payload, unsigned int length) {
  (void)topic;
  static char message[4096];
  const unsigned int n = length < sizeof(message) - 1 ? length : sizeof(message) - 1;
  memcpy(message, payload, n);
  message[n] = '\0';
  g_fogDanger = strstr(message, "\"danger\": true") != nullptr ||
                strstr(message, "\"danger\":true") != nullptr;
}

static void publishTelemetry(const SensorData &s) {
  if (!mqttClient.connected()) return;
  ModelState model;
  xSemaphoreTake(modelMutex, portMAX_DELAY);
  model = g_model;
  xSemaphoreGive(modelMutex);
  char body[512];
  const bool alarm = g_sleepButtonActive || model.tinySleepy || g_fogDanger;
  snprintf(body, sizeof(body),
    "{\"device\":\"esp32-sim-01\",\"alarm\":%s,\"eye\":\"%s\",\"driver\":\"%s\",\"sensors\":{\"speed\":%u,\"light\":%.1f,\"fog\":%.1f,\"rain\":%s,\"headlights_on\":%s}}",
    alarm ? "true" : "false", model.tinySleepy ? "SLEEPY" : "AWAKE",
    alarm ? "FATIGUE" : "ACTIVE", s.speedKmh, s.lux, s.humidity,
    s.rain ? "true" : "false", s.headlightsOn ? "true" : "false");
  mqttClient.publish(MQTT_TELEMETRY_TOPIC, body, false);
}

// Rules
Decision evaluateSituation(const SensorData &s, const ModelState &m, uint32_t nightLightsOffMs) {
  Decision d = {};
  d.s = s;
  d.driverSleepy = m.tinySleepy || (m.bigValid && m.bigSleepy);
  d.nightLightsOffMs = nightLightsOffMs;

  if (s.rain && s.fog)      d.speedLevel = LEVEL_RAIN_AND_FOG;
  else if (s.rain || s.fog) d.speedLevel = LEVEL_RAIN_OR_FOG;
  else                      d.speedLevel = 0;

  d.limitKmh = ROAD_SPEED_LIMIT_KMH - SPEED_DROP_KMH[d.speedLevel];
  d.lightsRequired = s.night || s.rain || s.fog;

  if (s.speedKmh == 0) {  // the car is stopped: no warning, no alert
    d.lightsRequired = false;
    d.level = ALERT_SAFE;
    d.reason = R_SAFE;
    return d;
  }

  const uint32_t speed = s.speedKmh;
  const bool dangerSpeed  = speed * 100 > (uint32_t)d.limitKmh * (100 + DANGER_OVER_PERCENT);
  const bool warningSpeed = speed > (uint32_t)d.limitKmh + WARNING_MARGIN_KMH;

  if (d.driverSleepy) {
    d.level = ALERT_DANGER;  d.reason = R_SLEEP;
  } else if (dangerSpeed) {
    d.level = ALERT_DANGER;  d.reason = R_OVERSPEED;
  } else if (nightLightsOffMs >= NIGHT_LIGHTS_DANGER_MS) {
    d.level = ALERT_DANGER;  d.reason = R_LIGHTS_OFF_LONG;
  } else if (RAIN_AND_FOG_IS_DANGER && s.rain && s.fog) {
    d.level = ALERT_DANGER;  d.reason = R_RAIN_AND_FOG;
  } else if (warningSpeed) {
    d.level = ALERT_WARNING; d.reason = R_SPEED;
  } else if (nightLightsOffMs >= NIGHT_LIGHTS_WARNING_MS) {
    d.level = ALERT_WARNING; d.reason = R_LIGHTS_OFF_NIGHT;
  } else if (s.rain || s.fog) {
    d.level = ALERT_WARNING; d.reason = R_WEATHER;
  } else {
    d.level = ALERT_SAFE;    d.reason = R_SAFE;
  }
  return d;
}

// Outputs
void applyAlert(AlertLevel level) {
  digitalWrite(PIN_LED_RED,    level == ALERT_DANGER  ? HIGH : LOW);
  digitalWrite(PIN_LED_YELLOW, level == ALERT_WARNING ? HIGH : LOW);
  digitalWrite(PIN_LED_GREEN,  level == ALERT_SAFE    ? HIGH : LOW);
  if (level == ALERT_DANGER) tone(PIN_BUZZER, BUZZER_HZ); 
  else                       noTone(PIN_BUZZER);
}

// Tasks
void readSensorTask(void *) {
  SensorData s = {};
  uint32_t sequence = 0;

  TickType_t lastWake = xTaskGetTickCount();
  TickType_t lastSpeed = lastWake - pdMS_TO_TICKS(SPEED_PERIOD_MS);  // read at once
  TickType_t lastEnv   = lastWake - pdMS_TO_TICKS(ENV_PERIOD_MS);

  while(true) {
    TickType_t now = xTaskGetTickCount();
    bool updated = false;

    pollGps();  // keep the GPS parser fed (example)

    if ((TickType_t)(now - lastSpeed) >= pdMS_TO_TICKS(SPEED_PERIOD_MS)) {
      s.speedKmh = readSpeedSensor();
      lastSpeed = now;
      updated = true;
    }

    if ((TickType_t)(now - lastEnv) >= pdMS_TO_TICKS(ENV_PERIOD_MS)) {
      s.lux = readLightingSensorLux();
      s.night = s.lux < NIGHT_LUX;
      s.fog = readFogSensor(s.humidity);
      s.rain = readRainSensor();
      s.headlightsOn = readHeadlightsSwitch();
      lastEnv = now;
      updated = true;

      Serial.printf("[SENSOR] speed=%u km/h | lux=%.0f (%s) | hum=%.0f%% (fog=%d) | rain=%d | lights=%s | gps=%s %.1f km/h\n",
                    s.speedKmh, s.lux, s.night ? "night" : "day", s.humidity, s.fog,
                    s.rain, s.headlightsOn ? "ON" : "OFF",
                    g_gpsFix ? "fix" : "no-fix", g_gpsSpeedKmh);
    }

    if (updated) {
      s.sequence = ++sequence;
      xQueueOverwrite(sensorQueue, &s);
    }

    vTaskDelayUntil(&lastWake, pdMS_TO_TICKS(SENSOR_TICK_MS));
  }
}

// TinyModel: edge model, runs on every photo received.
void tinyModelTask(void *) {
  if (!tinyModelBegin()) vTaskDelete(nullptr);  // the rest of the system keeps working
  while(true) {
    server.handleClient();

    // the photos stopped: do not keep an old "asleep" forever
    if (g_driverAsleep && millis() - g_lastFrameMs > MAX_GAP_MS) {
      g_driverAsleep = false;
      g_closedCount = 0;
      publishTiny(false, 0);
    }
    vTaskDelay(pdMS_TO_TICKS(TINY_MODEL_POLL_MS));
  }
}

// BigModel: MQTT Fog result plus sensor telemetry. MQTT stays on 1883 in Wokwi.
void bigModelTask(void *) {
  TickType_t lastWake = xTaskGetTickCount();
  bool wifiStarted = false;
  while(true) {
    if (WiFi.status() != WL_CONNECTED && !wifiStarted) {
      WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
      wifiStarted = true;
    }
    if (WiFi.status() == WL_CONNECTED) {
      if (!mqttClient.connected()) {
        mqttClient.setServer(MQTT_HOST, MQTT_PORT);
        mqttClient.setCallback(fogResultCallback);
        String clientId = String("car-safety-") + String((uint32_t)ESP.getEfuseMac(), HEX);
        if (mqttClient.connect(clientId.c_str())) mqttClient.subscribe(MQTT_RESULT_TOPIC, 1);
      }
      mqttClient.loop();
    }
    SensorData telemetry = {};
    xSemaphoreTake(decisionMutex, portMAX_DELAY);
    telemetry = g_decision.s;
    xSemaphoreGive(decisionMutex);

    uint32_t t = millis();
    BigModelResult r = bigModelPredict();
    uint32_t ms = millis() - t;

    xSemaphoreTake(modelMutex, portMAX_DELAY);
    g_model.bigValid = r.ok;
    g_model.bigSleepy = r.sleepy;
    g_model.bigMs = ms;
    xSemaphoreGive(modelMutex);
    publishTelemetry(telemetry);

    vTaskDelayUntil(&lastWake, pdMS_TO_TICKS(BIG_MODEL_PERIOD_MS));
  }
}

// AnalyzeResult: takes the sensor data from the queue, adds the model
// results, applies the rules, then wakes the Alert task.
void analyzeResultTask(void *) {
  SensorData s = {};
  bool haveSensors = false;
  bool lightsOffTiming = false;
  uint32_t lightsOffSince = 0;
  AlertLevel lastLevel = (AlertLevel)255;
  Reason lastReason = (Reason)255;

  while(true) {
    if (xQueueReceive(sensorQueue, &s, pdMS_TO_TICKS(ANALYZE_TIMEOUT_MS)) == pdTRUE) {
      haveSensors = true;
    }
    if (!haveSensors) continue;

    ModelState m;
    xSemaphoreTake(modelMutex, portMAX_DELAY);
    m = g_model;
    xSemaphoreGive(modelMutex);

    // Night + headlights OFF timer
    uint32_t now = millis();
    if (s.speedKmh > 0 && s.night && !s.headlightsOn) {  // counts only while driving
      if (!lightsOffTiming) { lightsOffTiming = true; lightsOffSince = now; }
    } else {
      lightsOffTiming = false;
    }
    uint32_t offMs = lightsOffTiming ? (now - lightsOffSince) : 0;

    Decision d = evaluateSituation(s, m, offMs);

    xSemaphoreTake(decisionMutex, portMAX_DELAY);
    g_decision = d;
    g_haveDecision = true;
    xSemaphoreGive(decisionMutex);

    xSemaphoreGive(alertSem);

    if (d.level != lastLevel || d.reason != lastReason) {
      Serial.printf("[ANALYZE] #%lu speed=%u limit=%u (level %u) sleepy=%d -> %s (%s) | tiny=%lu us big=%lu ms\n",
                    (unsigned long)d.s.sequence, d.s.speedKmh, d.limitKmh, d.speedLevel,
                    d.driverSleepy, levelText(d.level), reasonText(d.reason),
                    (unsigned long)m.tinyUs, (unsigned long)m.bigMs);
      lastLevel = d.level;
      lastReason = d.reason;
    }
  }
}

// Alert: highest priority. Woken by AnalyzeResult or directly by the
// SLEEP interrupt. Sets LEDs/buzzer, then tells Display to update.
void alertTask(void *) {
  AlertLevel lastApplied = (AlertLevel)255;

  while(true) {
    xSemaphoreTake(alertSem, portMAX_DELAY);

    Decision d;
    bool have;
    xSemaphoreTake(decisionMutex, portMAX_DELAY);
    d = g_decision;
    have = g_haveDecision;
    xSemaphoreGive(decisionMutex);

    AlertLevel level = have ? d.level : ALERT_SAFE;
    Reason reason = have ? d.reason : R_SAFE;

    // Interrupt path: do not wait for the next analysis cycle.
    if (g_sleepButtonActive && d.s.speedKmh > 0) {
      level = ALERT_DANGER;
      reason = R_SLEEP;
    }

    if (level != lastApplied) {
      applyAlert(level);
      lastApplied = level;
      Serial.printf("[ALERT] %s - %s\n", levelText(level), reasonText(reason));
    }

    xSemaphoreTake(decisionMutex, portMAX_DELAY);
    g_appliedLevel = level;
    g_appliedReason = reason;
    xSemaphoreGive(decisionMutex);

    // notify display task to write in lcd
    if (displayTaskHandle != nullptr) xTaskNotifyGive(displayTaskHandle);
  }
}

// Display: lowest priority. Runs after the Alert task (notification),
// and refreshes every second anyway.
static void lcdPrintRow(uint8_t row, const char *text) {
  char buf[21];
  snprintf(buf, sizeof(buf), "%-20s", text);
  lcd.setCursor(0, row);
  lcd.print(buf);
}

void displayTask(void *) {
  while(true) {
    ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(DISPLAY_REFRESH_MS));

    Decision d;
    bool have;
    Reason reason;
    xSemaphoreTake(decisionMutex, portMAX_DELAY);
    d = g_decision;
    have = g_haveDecision;
    reason = g_appliedReason;
    xSemaphoreGive(decisionMutex);

    if (!have) {
      lcdPrintRow(0, "Smart Car Safety");
      lcdPrintRow(1, "Collecting data...");
      lcdPrintRow(2, "");
      lcdPrintRow(3, "");
      continue;
    }

    char line[21];

    snprintf(line, sizeof(line), "Speed:%3u  Limit:%3u",
             (unsigned)d.s.speedKmh, (unsigned)d.limitKmh);
    lcdPrintRow(0, line);

    snprintf(line, sizeof(line), "Rain:%c Fog:%c Night:%c",
             d.s.rain ? 'Y' : 'N', d.s.fog ? 'Y' : 'N', d.s.night ? 'Y' : 'N');
    lcdPrintRow(1, line);

    if (d.s.headlightsOn)        lcdPrintRow(2, "Lights:ON");
    else if (d.lightsRequired)   lcdPrintRow(2, "Lights:OFF TURN ON!");
    else                         lcdPrintRow(2, "Lights:OFF");

    lcdPrintRow(3, reasonText(reason));
  }
}

//  Setup 
void setup() {
  Serial.begin(115200);
  mqttNetwork.setCACert(MQTT_CA_CERT);

  pinMode(PIN_LED_RED, OUTPUT);
  pinMode(PIN_LED_YELLOW, OUTPUT);
  pinMode(PIN_LED_GREEN, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  digitalWrite(PIN_LED_RED, LOW);
  digitalWrite(PIN_LED_YELLOW, LOW);
  digitalWrite(PIN_LED_GREEN, LOW);

  pinMode(PIN_RAIN_SW, INPUT);
  pinMode(PIN_LIGHTS_SW, INPUT);
  pinMode(PIN_SLEEP_BTN, INPUT_PULLUP);
  analogReadResolution(12);

  Wire.begin(PIN_LCD_SDA, PIN_LCD_SCL);
  lcd.init();
  lcd.backlight();
  lcd.clear();
  lcdPrintRow(0, "Smart Car Safety");
  lcdPrintRow(1, "Starting...");

  dht.setup(PIN_DHT, DHTesp::DHT22);

  GPS.setRxBufferSize(1024);
  GPS.begin(9600, SERIAL_8N1, PIN_GPS_RX, PIN_GPS_TX);

  sensorQueue   = xQueueCreate(1, sizeof(SensorData));
  alertSem      = xSemaphoreCreateBinary();
  modelMutex    = xSemaphoreCreateMutex();
  decisionMutex = xSemaphoreCreateMutex();

  if (!sensorQueue || !alertSem || !modelMutex || !decisionMutex) {
    Serial.println("ERROR: FreeRTOS object creation failed");
    lcdPrintRow(0, "RTOS INIT ERROR");
    while (true) vTaskDelay(pdMS_TO_TICKS(1000));
  }

  attachInterrupt(digitalPinToInterrupt(PIN_SLEEP_BTN), sleepButtonIsr, FALLING);

  Serial.println("\n=== Smart Car Safety / FreeRTOS ===");
  Serial.printf("Road limit %u km/h | night < %.0f lux | fog >= %.0f%% humidity\n",
                ROAD_SPEED_LIMIT_KMH, NIGHT_LUX, FOG_HUMIDITY_PERCENT);
  Serial.println("Controls: SPEED knob, light sensor, DHT22 humidity, RAIN switch, HEADLIGHTS switch, SLEEP button");

  // Priority: larger number = higher priority.
  xTaskCreatePinnedToCore(displayTask,       "Display",   4096, nullptr, 1, &displayTaskHandle, 1);
  xTaskCreatePinnedToCore(alertTask,         "Alert",     4096, nullptr, 5, nullptr, 1);
  xTaskCreatePinnedToCore(readSensorTask,    "ReadSensor",4096, nullptr, 4, nullptr, 1);
  xTaskCreatePinnedToCore(tinyModelTask,     "TinyModel",16384, nullptr, 1, nullptr, 1);  // slow work: low priority
  xTaskCreatePinnedToCore(analyzeResultTask, "Analyze",   4096, nullptr, 3, nullptr, 1);
  xTaskCreatePinnedToCore(bigModelTask,      "BigModel",  4096, nullptr, 2, nullptr, 1);
}

void loop() {
  vTaskDelete(nullptr);  // all work runs in FreeRTOS tasks so we kill the esp32 loop
}
