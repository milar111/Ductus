// =============================================================================
//  VBSM Pen Plotter -- ESP32 firmware for the VBSM_pcb board
// =============================================================================
//  Plays back machine_instructions.txt ("x,y,pen" per line, pen describes the
//  segment INTO that point: 1 = draw to it, 0 = lift and travel to it), and
//  anything the web page converts into that format (SVG files, freehand
//  drawings).
//
//  HARDWARE (VBSM_pcb, see hardware/PCB_CONTEXT_PROMPT.md)
//    ESP32-WROOM-32E-N8      (NOT an -R2 variant: on those IO16 belongs to PSRAM)
//    3x MKS TMC2209 V2.0     STEP/DIR + one shared single-wire UART, addresses 0/1/2
//    17HS8401 NEMA17 motors, 12 V supply, hobby servo for the pen
//
//  PIN MAP (from the schematic netlist; every pin checked against the
//  ESP32-WROOM-32E datasheet pin table)
//    X  STEP IO18  DIR IO4       driver UART address 0 (MS1=MS2=GND)
//    Y  STEP IO13  DIR IO15      driver UART address 1 (MS1=3V3)
//    3  STEP IO26  DIR IO27      driver UART address 2 (MS2=3V3)
//    EN (all drivers, active LOW, 10k pull-up keeps them off at boot)  IO32
//    TMC UART  TX IO17 (through the 1k)   RX IO16 (straight to the bus)
//    servo IO21     endstops X IO19, Y IO14, spare IO25 (pressed = LOW)
//
//  ARCHITECTURE
//    step interrupt  25 kHz hardware timer -> pc_tick() -> GPIO registers
//    motion task     core 1, priority 5: job reader, look-ahead planner,
//                    segment generator, homing, TMC2209 UART
//    loop()          web server only; talks to the motion task through a queue
//
//  Board: "ESP32 Dev Module". No external libraries.
// =============================================================================

#include <WiFi.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include <LittleFS.h>
#include <Preferences.h>
#include <Update.h>
#include "esp_system.h"
#include "soc/gpio_reg.h"
#include "webui.h"
#include "plotter_core.h"   // all of the maths, shared with firmware/test/

// ----------------------------------------------------------------- WiFi
// Optional compile-time network. Normally you set it from the web page
// (Settings -> WiFi); with no network it starts its own access point.
static const char *WIFI_SSID = "";
static const char *WIFI_PASS = "";
static const char *AP_SSID   = "vbsm-plotter";
static const char *AP_PASS   = "plotter123";   // >= 8 chars
static const char *HOSTNAME  = "vbsm";         // -> http://vbsm.local
static const char *FW_VERSION = "2026.10.11";  // shown on the page and in every report

// ----------------------------------------------------------------- pins
static const int PIN_STEP[3] = {18, 13, 26};
static const int PIN_DIR[3]  = {4, 15, 27};
static const int PIN_EN      = 32;
static const int PIN_TMC_RX  = 16;
static const int PIN_TMC_TX  = 17;
static const int PIN_SERVO   = 21;
static const int PIN_SW[3]   = {19, 14, 25};   // X, Y, spare
static const uint8_t TMC_ADDR[3] = {0, 1, 2};
static const float   TMC_RSENSE  = 0.11f;     // MKS TMC2209 V2.0: R0805 0R11 (Makerbase schematic)

static const uint32_t TICK_HZ = 25000;

// ----------------------------------------------------------------- config
enum : uint8_t { HOME_MANUAL = 0, HOME_SWITCH = 1, HOME_STALL = 2 };

struct Config {
  // machine
  float maxX = 200, maxY = 200;          // work area, mm
  float mmPerRevX = 40, mmPerRevY = 40;  // GT2 belt on a 20-tooth pulley = 40 mm
  uint16_t microsteps = 16;
  uint16_t motorSteps = 200;             // 1.8 degree motor
  bool coreXY = false;
  uint8_t motor3 = PC_MOTOR3_NONE;
  bool invX = false, invY = false, inv3 = false;
  // motion
  float drawSpeed = 40, travelSpeed = 120, accel = 1500, junctionDev = 0.02f;
  // job placement
  bool keepCoords = true;                // plot the file's own coordinates (tools/write.py --paper:
                                         // the paper's corner sits on the origin); false = move the
                                         // drawing's lower-left corner onto the origin
  bool autoFit = true;
  float offX = 0, offY = 0;
  // pen
  uint16_t penUpUs = 1500, penDownUs = 1150, penSettleMs = 150;
  // drivers
  float runCurrent = 0.8f, holdFrac = 0.4f;
  uint16_t idleOffS = 0;                 // 0 = keep holding position
  // homing
  uint8_t homeMode = HOME_MANUAL;
  float homeSpeed = 25, homeBackoff = 3, homeCurrent = 0.5f;
  bool switchNC = false;                 // normally-closed switches (pressed = HIGH)
  uint16_t sgThreshold = 80;             // stall when SG_RESULT < this (0..510)
  // marked paper: corners in work-area mm (bottom-left, bottom-right, top-right, top-left)
  float cornerX[4] = {0, 0, 0, 0}, cornerY[4] = {0, 0, 0, 0};
  uint8_t cornerMask = 0;                // bit i = corner i marked
  bool usePaper = true;                  // place jobs on the marked sheet once all 4 corners are marked
  // Z (pen servo) calibration
  bool zLock = false;                    // once calibrated: the servo may never leave [zMin, zMax]
  uint16_t zMin = 500, zMax = 2500;
  bool autoLift = true;                  // lift the pen before every jog / go-to (never drag it)
  bool relower = false;                  // ...and put it back down once the move is done
  uint8_t park = 0;                      // after a job: 0 stay, 1 go to the origin, 2 go to the far corner
  // usable area, relative to the homed position (switch / StallGuard homing)
  float areaOffX = 0, areaOffY = 0;
} cfg;

static PlotterCfg geo() {
  PlotterCfg g;
  g.stepsPerMmX = (float)cfg.motorSteps * cfg.microsteps / cfg.mmPerRevX;
  g.stepsPerMmY = (float)cfg.motorSteps * cfg.microsteps / cfg.mmPerRevY;
  g.maxX = cfg.maxX; g.maxY = cfg.maxY;
  g.coreXY = cfg.coreXY;
  g.motor3 = cfg.coreXY ? (uint8_t)PC_MOTOR3_NONE : cfg.motor3;
  return g;
}

Preferences prefs;
WebServer server(80);

// ----------------------------------------------------------------- shared state
// The ring and stepper are touched by the interrupt; everything else by the
// motion task, and only READ by the web handlers.
PcRing    ring;
PcStepper stepper;
PcPlanner planner;
PcMotionCfg mcfg;

volatile bool    isrAbort = false, isrAbortDone = false;
volatile int8_t  isrTrigPin = -1;          // armed endstop GPIO, -1 = none
volatile bool    isrTrigHit = false;
volatile uint8_t isrInvMask = 0;           // DIR inversion per motor
static uint32_t  stepBits0[3], stepBits1[3], dirBits0[3], dirBits1[3];
static volatile uint32_t pulseLo0 = 0, pulseLo1 = 0;
static uint8_t   trigCount = 0;

enum RunState : uint8_t { ST_IDLE, ST_RUNNING, ST_PAUSING, ST_PAUSED, ST_STOPPING, ST_HOMING, ST_DONE, ST_ERROR };
volatile RunState state = ST_IDLE;
volatile bool penIsDown = false, motorsOn = false, homed = false;
volatile uint32_t jobTotal = 0, jobDone = 0;
float jobMinX = 0, jobMinY = 0, jobScale = 1.0f;
int32_t originX = 0, originY = 0;          // Cartesian steps of the work-area origin
char drvState[3][24] = {"?", "?", "?"};
bool drvConfigured[3] = {false, false, false};
char stateMsg[120] = "booting";
SemaphoreHandle_t msgLock = nullptr;      // created first thing in setup()
static void lockMsg()   { if (msgLock) xSemaphoreTake(msgLock, portMAX_DELAY); }
static void unlockMsg() { if (msgLock) xSemaphoreGive(msgLock); }

// Event log: every message, with the time since boot, kept in RAM (the last
// LOG_N) for the Diagnostics card, /diag and the serial "log" command.
static const int LOG_N = 48;
struct LogEntry { uint32_t ms; char t[116]; };
static LogEntry logBuf[LOG_N];
static uint32_t logCount = 0;

static void setMsg(const char *fmt, ...) {
  char tmp[120];
  va_list ap; va_start(ap, fmt); vsnprintf(tmp, sizeof(tmp), fmt, ap); va_end(ap);
  lockMsg();
  strcpy(stateMsg, tmp);
  bool repeat = logCount && strcmp(logBuf[(logCount - 1) % LOG_N].t, tmp) == 0;
  if (!repeat) {
    LogEntry &e = logBuf[logCount % LOG_N];
    e.ms = millis(); strncpy(e.t, tmp, sizeof(e.t) - 1); e.t[sizeof(e.t) - 1] = 0;
    logCount++;
  }
  unlockMsg();
  Serial.printf("[VBSM %lus] %s\n", (unsigned long)(millis() / 1000), tmp);
}

// Survives a software reset, watchdog or brownout (not a power-off): where a
// running job had got to, so the log can say where to resume after a crash.
static const uint32_t RTC_MAGIC = 0x5642534Du;   // "VBSM"
RTC_NOINIT_ATTR uint32_t rtcMagic, rtcJobDone, rtcJobTotal;

static const char *resetReason() {
  switch (esp_reset_reason()) {
    case ESP_RST_POWERON:  return "power-on";
    case ESP_RST_SW:       return "software restart";
    case ESP_RST_PANIC:    return "CRASH (panic)";
    case ESP_RST_INT_WDT:  return "CRASH (interrupt watchdog)";
    case ESP_RST_TASK_WDT: return "CRASH (task watchdog)";
    case ESP_RST_WDT:      return "CRASH (watchdog)";
    case ESP_RST_BROWNOUT: return "BROWNOUT (3.3 V dipped: power supply / servo stall?)";
    case ESP_RST_EXT:      return "reset button";
    case ESP_RST_DEEPSLEEP:return "deep sleep";
    default:               return "unknown";
  }
}
static String getMsg() {
  char tmp[120];
  lockMsg(); strcpy(tmp, stateMsg); unlockMsg();
  return String(tmp);
}

static const char *JOB_PATH = "/job.txt";

// ============================================================== step interrupt
// Runs every 40 us. Ends the previous tick's STEP pulses (40 us high, far above
// the TMC2209's ~100 ns minimum), then asks pc_tick() what to do. DIR is
// written one full tick before the first STEP of a block that changes it.
void IRAM_ATTR onStepTick() {
  if (pulseLo0) { REG_WRITE(GPIO_OUT_W1TC_REG, pulseLo0); pulseLo0 = 0; }
  if (pulseLo1) { REG_WRITE(GPIO_OUT1_W1TC_REG, pulseLo1); pulseLo1 = 0; }

  if (isrAbort) {
    ring.tail = ring.head;
    stepper.segLeft = 0;
    stepper.busy = false;
    isrAbort = false;
    isrAbortDone = true;
    return;
  }
  if (isrTrigHit) {               // stay stopped until the task has resynced the planner
    ring.tail = ring.head; stepper.segLeft = 0; stepper.busy = false;
    return;
  }
  int8_t tp = isrTrigPin;
  if (tp >= 0) {
    uint32_t v = tp >= 32 ? (REG_READ(GPIO_IN1_REG) >> (tp - 32)) & 1 : (REG_READ(GPIO_IN_REG) >> tp) & 1;
    bool pressed = cfg.switchNC ? v : !v;
    trigCount = pressed ? (uint8_t)(trigCount + 1) : 0;
    if (trigCount >= 4) {          // 160 us of agreement: the board's 1k/100n RC already filters bounce
      isrTrigPin = -1; trigCount = 0; isrTrigHit = true;
      ring.tail = ring.head; stepper.segLeft = 0; stepper.busy = false;
      return;
    }
  }

  PcTickOut o = pc_tick(stepper, ring);
  if (o.dirChanged) {
    uint8_t lv = stepper.dirNeg ^ isrInvMask;
    uint32_t s0 = 0, c0 = 0, s1 = 0, c1 = 0;
    for (int i = 0; i < 3; i++) {
      if ((lv >> i) & 1) { s0 |= dirBits0[i]; s1 |= dirBits1[i]; }
      else               { c0 |= dirBits0[i]; c1 |= dirBits1[i]; }
    }
    if (s0) REG_WRITE(GPIO_OUT_W1TS_REG, s0);
    if (c0) REG_WRITE(GPIO_OUT_W1TC_REG, c0);
    if (s1) REG_WRITE(GPIO_OUT1_W1TS_REG, s1);
    if (c1) REG_WRITE(GPIO_OUT1_W1TC_REG, c1);
  }
  if (o.stepMask) {
    uint32_t s0 = 0, s1 = 0;
    for (int i = 0; i < 3; i++)
      if ((o.stepMask >> i) & 1) { s0 |= stepBits0[i]; s1 |= stepBits1[i]; }
    if (s0) REG_WRITE(GPIO_OUT_W1TS_REG, s0);
    if (s1) REG_WRITE(GPIO_OUT1_W1TS_REG, s1);
    pulseLo0 = s0; pulseLo1 = s1;
  }
}

static void pinBits(int pin, uint32_t &b0, uint32_t &b1) {
  b0 = pin < 32 ? (1u << pin) : 0;
  b1 = pin >= 32 ? (1u << (pin - 32)) : 0;
}

// ============================================================== TMC2209 UART
// Single wire: TX goes through the 1k onto PDN_UART, RX sits on the bus, so
// every byte we send is echoed back to us first and must be discarded.
// Only the motion task calls these.
HardwareSerial &TMC = Serial2;

static bool tmcRx(uint8_t *buf, int n, uint32_t timeoutMs) {
  uint32_t t0 = millis();
  int got = 0;
  while (got < n) {
    if (TMC.available()) buf[got++] = (uint8_t)TMC.read();
    else if (millis() - t0 > timeoutMs) return false;
  }
  return true;
}
static bool tmcWrite(uint8_t addr, uint8_t reg, uint32_t v) {
  uint8_t f[8], echo[8];
  pc_tmcWriteFrame(f, addr, reg, v);
  while (TMC.available()) TMC.read();
  TMC.write(f, 8); TMC.flush();
  return tmcRx(echo, 8, 5) && memcmp(f, echo, 8) == 0;
}
static bool tmcRead(uint8_t addr, uint8_t reg, uint32_t &v) {
  uint8_t f[4], in[12];
  pc_tmcReadRequest(f, addr, reg);
  for (int attempt = 0; attempt < 2; attempt++) {
    while (TMC.available()) TMC.read();
    TMC.write(f, 4); TMC.flush();
    if (tmcRx(in, 12, 8) && memcmp(f, in, 4) == 0 && pc_tmcParseReply(in + 4, reg, v)) return true;
    delay(2);
  }
  return false;
}

static bool motorUsed(int i) {
  if (i < 2) return true;
  return !cfg.coreXY && cfg.motor3 == PC_MOTOR3_COPY_Y;
}

static uint32_t ihold_irun(float amps) {
  bool vs;
  uint8_t cs = pc_tmcCurrentScale(amps, TMC_RSENSE, vs);
  uint8_t hold = (uint8_t)lroundf(cs * cfg.holdFrac);
  return (8u << 16) | ((uint32_t)cs << 8) | hold;
}

// Configure one driver; returns false and records why if it does not answer.
static bool tmcSetup(int i, float amps) {
  uint8_t a = TMC_ADDR[i];
  drvConfigured[i] = false;
  uint32_t ioin = 0, cnt0 = 0, cnt1 = 0, chop = 0;
  if (!tmcRead(a, TMC_IOIN, ioin)) { strcpy(drvState[i], "no reply"); return false; }
  if ((ioin >> 24) != 0x21) { snprintf(drvState[i], 24, "bad version %02x", (unsigned)(ioin >> 24)); return false; }
  tmcRead(a, TMC_IFCNT, cnt0);
  bool vs;
  pc_tmcCurrentScale(amps, TMC_RSENSE, vs);
  if (!tmcRead(a, TMC_CHOPCONF, chop)) chop = 0x10000053;   // datasheet reset value
  chop &= ~((0xFu << 24) | (1u << 17));
  chop |= ((uint32_t)pc_tmcMres(cfg.microsteps) << 24) | (1u << 28) | (vs ? (1u << 17) : 0);
  if ((chop & 0xF) < 3) chop = (chop & ~0xFu) | 3;          // TOFF >= 3 or the bridge stays off
  // GCONF: external sense resistors, StealthChop, pdn_disable (UART owns the
  // pin), microsteps from MRES, multistep_filt.
  int writes = 0;
  writes += tmcWrite(a, TMC_GCONF, (1u << 6) | (1u << 7) | (1u << 8));
  writes += tmcWrite(a, TMC_CHOPCONF, chop);
  writes += tmcWrite(a, TMC_IHOLD_IRUN, ihold_irun(amps));
  writes += tmcWrite(a, TMC_TPOWERDOWN, 20);
  writes += tmcWrite(a, TMC_TPWMTHRS, 0);                    // StealthChop at every speed
  writes += tmcWrite(a, TMC_TCOOLTHRS, 0xFFFFF);             // StallGuard -> DIAG at every speed
  writes += tmcWrite(a, TMC_SGTHRS, cfg.sgThreshold / 2 > 255 ? 255 : cfg.sgThreshold / 2);
  writes += tmcWrite(a, TMC_GSTAT, 0x7);
  tmcRead(a, TMC_IFCNT, cnt1);
  uint8_t acked = (uint8_t)(cnt1 - cnt0);
  if (acked != 8) { snprintf(drvState[i], 24, "%u/8 writes", acked); return false; }
  bool vs2; uint8_t cs = pc_tmcCurrentScale(amps, TMC_RSENSE, vs2);
  snprintf(drvState[i], 24, "ok %.2fA", pc_tmcCurrentFromScale(cs, TMC_RSENSE, vs2));
  (void)writes;
  drvConfigured[i] = true;
  return true;
}

static bool tmcSetupAll() {
  bool all = true;
  for (int i = 0; i < 3; i++) {
    if (!motorUsed(i)) { strcpy(drvState[i], "unused"); continue; }
    if (!tmcSetup(i, cfg.runCurrent)) all = false;
  }
  return all;
}

static void tmcSetCurrent(float amps) {
  for (int i = 0; i < 3; i++) if (motorUsed(i)) tmcWrite(TMC_ADDR[i], TMC_IHOLD_IRUN, ihold_irun(amps));
}

// Called when idle: refresh the per-driver status shown on the page.
static void tmcPollStatus() {
  for (int i = 0; i < 3; i++) {
    if (!motorUsed(i)) continue;
    uint32_t s, g = 0;
    if (!tmcRead(TMC_ADDR[i], TMC_DRV_STATUS, s)) { strcpy(drvState[i], "no reply"); drvConfigured[i] = false; continue; }
    tmcRead(TMC_ADDR[i], TMC_GSTAT, g);
    // GSTAT.reset: the driver lost power (12 V off/on) and forgot every
    // register. Re-send them, and also when it has just started answering.
    if ((g & 1) || !drvConfigured[i]) {
      if ((g & 1) && motorsOn) homed = false;
      tmcSetup(i, cfg.runCurrent);
      continue;
    }
    if (s & 0x2)        strcpy(drvState[i], "OVERTEMP");
    else if (s & 0x3C)  strcpy(drvState[i], "SHORT");
    else if (s & 0x1)   strcpy(drvState[i], "hot (>120C)");
    else if (strncmp(drvState[i], "ok", 2) != 0) {   // fault cleared: show the current again
      bool vs; uint8_t cs = pc_tmcCurrentScale(cfg.runCurrent, TMC_RSENSE, vs);
      snprintf(drvState[i], 24, "ok %.2fA", pc_tmcCurrentFromScale(cs, TMC_RSENSE, vs));
    }
  }
}

// ============================================================== pen + motors
volatile uint16_t servoUs = 1500;            // where the servo was last sent
static uint16_t zClamp(int us) {
  int lo = cfg.zLock ? cfg.zMin : 500, hi = cfg.zLock ? cfg.zMax : 2500;
  return (uint16_t)(us < lo ? lo : (us > hi ? hi : us));
}
static void servoWriteUs(uint16_t us) {
  us = zClamp(us);
  servoUs = us;
  ledcWrite(PIN_SERVO, (uint32_t)((float)us * 65536.0f / 20000.0f));
}
static void penSet(bool down) {
  uint16_t target = zClamp(down ? cfg.penDownUs : cfg.penUpUs);
  if (down == penIsDown && servoUs == target) return;
  penIsDown = down;
  servoWriteUs(target);
  vTaskDelay(pdMS_TO_TICKS(cfg.penSettleMs));   // drawing before the pen lands smears every stroke start
}
static bool motionIdle();
bool relowerPending = false;
// The safety lift: never drag the pen across the paper on a manual move.
static void liftForMove() {
  if (!cfg.autoLift || !penIsDown) return;
  while (!motionIdle()) { planner.generate(ring, mcfg); vTaskDelay(1); }
  penSet(false);
  relowerPending = cfg.relower;
}
static void motorsEnable(bool on) {
  if (on == motorsOn) return;
  digitalWrite(PIN_EN, on ? LOW : HIGH);
  motorsOn = on;
  if (on) vTaskDelay(pdMS_TO_TICKS(5));
  else homed = false;            // a free-wheeling motor can be pushed: position is no longer known
}

static bool motionIdle() { return planner.empty() && ring.empty() && stepper.segLeft == 0; }

// Cartesian steps where the motors actually are right now.
static void rawCart(int32_t &x, int32_t &y) {
  long cx, cy;
  pc_cartesianFromMotor(geo(), stepper.pos[0], stepper.pos[1], cx, cy);
  x = (int32_t)cx; y = (int32_t)cy;
}

// Throw away all queued motion now (E-stop, homing trigger) and resync the
// planner to where the motors really stopped.
static void abortMotion() {
  isrAbortDone = false;
  isrAbort = true;
  uint32_t t0 = millis();
  while (!isrAbortDone && millis() - t0 < 50) vTaskDelay(1);
  int32_t x, y; rawCart(x, y);
  planner.reset(x, y);
  isrTrigHit = false;            // release the hold a switch trigger put on the interrupt
}

static void applyMotionCfg() {
  mcfg.tickHz = (float)TICK_HZ;
  mcfg.junctionDev = cfg.junctionDev;
  isrInvMask = (uint8_t)((cfg.invX ? 1 : 0) | (cfg.invY ? 2 : 0) | (cfg.inv3 ? 4 : 0));
  // Only called while nothing moves: put every DIR pin where the interrupt
  // believes it is, so an inverted axis is right on its very first step.
  uint8_t lv = stepper.dirNeg ^ isrInvMask;
  for (int i = 0; i < 3; i++) digitalWrite(PIN_DIR[i], (lv >> i) & 1);
}

// Queue a move to work-area coordinates (mm). Returns false when the planner
// is full (call again later).
static bool queueMoveMm(float x, float y, float speed, bool clamp) {
  PlotterCfg g = geo();
  if (clamp) { x = pc_clamp(x, 0, g.maxX); y = pc_clamp(y, 0, g.maxY); }
  int32_t tx = originX + (int32_t)lroundf(x * g.stepsPerMmX);
  int32_t ty = originY + (int32_t)lroundf(y * g.stepsPerMmY);
  return planner.add(g, mcfg, tx, ty, speed, cfg.accel);
}
static float posXmm() { int32_t x, y; rawCart(x, y); return (x - originX) / geo().stepsPerMmX; }
static float posYmm() { int32_t x, y; rawCart(x, y); return (y - originY) / geo().stepsPerMmY; }
// Where the head will be once everything already queued has run.
static float planEndXmm() { return (planner.posX - originX) / geo().stepsPerMmX; }
static float planEndYmm() { return (planner.posY - originY) / geo().stepsPerMmY; }

static void saveCfg();

// ============================================================== marked paper
PcPaper paper;
static bool paperActive() { return cfg.usePaper && paper.ok; }
static void updatePaper() {
  paper = cfg.cornerMask == 0xF ? pc_fitPaper(cfg.cornerX, cfg.cornerY) : PcPaper();
}

// The WiFi writing engine on the computer (tools/plot_station.py) announces
// itself here every few seconds, so the page knows where to send text.
String stationUrl;
// The page fetches from this address, so accept only a plain http://host:port.
static bool validStationUrl(const String &u) {
  if (!u.startsWith("http://") || u.length() > 60) return false;
  String r = u.substring(7);
  int c = r.indexOf(':');
  if (c < 1 || c == (int)r.length() - 1) return false;
  for (int i = 0; i < c; i++) if (!(isalnum(r[i]) || r[i] == '.' || r[i] == '-')) return false;
  for (int i = c + 1; i < (int)r.length(); i++) if (!isdigit(r[i])) return false;
  return true;
}
uint32_t stationSeen = 0;

// ============================================================== commands
enum CmdType : uint8_t { C_START, C_PAUSE, C_RESUME, C_STOP, C_ESTOP, C_HOME, C_ORIGIN,
                         C_JOG, C_PEN, C_OFF, C_APPLY, C_SGTEST,
                         C_MARK, C_GOTO, C_TRACE, C_PENADJ, C_PAPERCLR,
                         C_PENSET, C_SERVO, C_ZSET, C_ZLOCK, C_AREA, C_FRAME };
struct Cmd { CmdType t; float a, b; };
QueueHandle_t cmdQ;
static void post(CmdType t, float a = 0, float b = 0) { Cmd c{t, a, b}; xQueueSend(cmdQ, &c, 0); }

// ============================================================== job file
// Buffered line reader: one flash read per 512 bytes instead of per byte.
struct LineReader {
  File f; uint8_t buf[512]; int n = 0, i = 0;
  bool open(const char *p) { f = LittleFS.open(p, "r"); n = i = 0; return (bool)f; }
  void close() { if (f) f.close(); }
  bool line(char *out, size_t cap) {
    size_t k = 0;
    for (;;) {
      if (i >= n) { n = f ? f.read(buf, sizeof(buf)) : 0; i = 0; if (n <= 0) { out[k] = 0; return k > 0; } }
      char c = (char)buf[i++];
      if (c == '\n') { out[k] = 0; return true; }
      if (c != '\r' && k < cap - 1) out[k++] = c;
    }
  }
} job;

// Job point -> where it is drawn. (sx, sy): on the sheet (or work area) before
// the paper rotation; (mx, my): work-area mm, what the motors are sent to.
static void jobPoint(float x, float y, float &sx, float &sy, float &mx, float &my) {
  sx = (x - jobMinX) * jobScale + cfg.offX;
  sy = (y - jobMinY) * jobScale + cfg.offY;
  if (paperActive()) pc_paperToMachine(paper, sx, sy, mx, my);
  else { mx = sx; my = sy; }
}

// What scanJob() finds out about the uploaded job, for the page and for /start.
uint32_t jobOutside = 0;                   // points that would be squashed against the work-area edge
float jobEstS = 0, jobDrawMm = 0, jobTravelMm = 0;
uint32_t jobLifts = 0;
float frameX0 = 0, frameY0 = 0, frameX1 = 0, frameY1 = 0;   // job extent on the sheet
uint32_t jobStartMs = 0, jobFrom = 0;

// Time estimate: the real planner and segment generator run over the whole job
// without motors, adding up the segment durations, plus the pen moves.
static PcPlanner estPlanner;
static PcRing estRing;
static double estDrain(bool all) {
  double ticks = 0;
  do {
    estPlanner.generate(estRing, mcfg);
    for (uint32_t i = estRing.tail; i != estRing.head; i++) {
      const PcSegment &g = estRing.seg[i % PC_RING];
      ticks += (double)g.steps * 65536.0 / g.inc;
    }
    estRing.tail = estRing.head;
  } while (all && !estPlanner.empty());
  return ticks / mcfg.tickHz;
}

static void scanJob() {
  jobTotal = 0; jobScale = 1.0f; jobMinX = jobMinY = 0;
  jobOutside = 0; jobEstS = jobDrawMm = jobTravelMm = 0; jobLifts = 0;
  LineReader r;
  if (!r.open(JOB_PATH)) return;
  float minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
  char line[64];
  while (r.line(line, sizeof(line))) {
    float x, y; int p;
    if (!pc_parsePoint(line, x, y, p)) continue;
    jobTotal = jobTotal + 1;
    minX = min(minX, x); maxX = max(maxX, x);
    minY = min(minY, y); maxY = max(maxY, y);
  }
  r.close();
  if (!jobTotal) return;
  PlotterCfg g = geo();
  if (paperActive()) { g.maxX = paper.W; g.maxY = paper.H; }   // coordinates are the sheet's
  g.maxX -= cfg.offX; g.maxY -= cfg.offY;
  if (cfg.keepCoords) {
    // Margins and paper position are part of the file: keep them, and when it
    // is too big shrink about the origin so the paper corner stays put.
    jobMinX = jobMinY = 0;
    jobScale = pc_fitScale(g, maxX, maxY, cfg.autoFit);
  } else {
    jobMinX = minX; jobMinY = minY;
    jobScale = pc_fitScale(g, maxX - minX, maxY - minY, cfg.autoFit);
  }
  // Second pass, through the same mapping the job runner uses.
  PlotterCfg mg = geo();
  if (!r.open(JOB_PATH)) return;
  estPlanner.reset(0, 0);
  estRing.head = 0; estRing.tail = 0;
  double secs = 0;
  int pen = 0;
  float lx = 0, ly = 0;
  bool first = true;
  frameX0 = frameY0 = 1e9; frameX1 = frameY1 = -1e9;
  while (r.line(line, sizeof(line))) {
    float x, y, sx, sy, mx, my; int p;
    if (!pc_parsePoint(line, x, y, p)) continue;
    jobPoint(x, y, sx, sy, mx, my);
    frameX0 = min(frameX0, sx); frameX1 = max(frameX1, sx);
    frameY0 = min(frameY0, sy); frameY1 = max(frameY1, sy);
    if (mx < -0.05f || my < -0.05f || mx > mg.maxX + 0.05f || my > mg.maxY + 0.05f) jobOutside++;
    float d = first ? 0 : hypotf(mx - lx, my - ly);
    if (p == 1) jobDrawMm += d; else jobTravelMm += d;
    if (p != pen) { secs += estDrain(true) + cfg.penSettleMs / 1000.0; pen = p; if (p == 1) jobLifts++; }
    int32_t tx = (int32_t)lroundf(mx * mg.stepsPerMmX), ty = (int32_t)lroundf(my * mg.stepsPerMmY);
    while (!estPlanner.add(mg, mcfg, tx, ty, p == 1 ? cfg.drawSpeed : cfg.travelSpeed, cfg.accel)) secs += estDrain(false);
    lx = mx; ly = my; first = false;
  }
  r.close();
  jobEstS = (float)(secs + estDrain(true));
}

// ============================================================== homing
static float homeDist(int axis) { return (axis == 0 ? cfg.maxX : cfg.maxY) + 20.0f; }

static bool swPressed(int idx) {
  int v = digitalRead(PIN_SW[idx]);
  return cfg.switchNC ? v == HIGH : v == LOW;
}

// Move one axis by `mm` (raw, no limits) and run until done or triggered.
// mode: 0 = plain, 1 = stop on switch, 2 = stop on StallGuard.
static bool homeMove(int axis, float mm, float speed, int mode, bool &hit) {
  PlotterCfg g = geo();
  int32_t x = planner.posX, y = planner.posY;
  if (axis == 0) x += (int32_t)lroundf(mm * g.stepsPerMmX);
  else           y += (int32_t)lroundf(mm * g.stepsPerMmY);
  hit = false;
  isrTrigHit = false;
  if (mode == 1) { trigCount = 0; isrTrigPin = (int8_t)PIN_SW[axis]; }
  planner.add(g, mcfg, x, y, speed, cfg.accel);
  int32_t sx, sy; rawCart(sx, sy);
  const float ignoreMm = 3.0f;    // StallGuard reads low while accelerating
  uint8_t lowReads = 0;
  while (true) {
    planner.generate(ring, mcfg);
    Cmd c;
    if (xQueuePeek(cmdQ, &c, 0) && (c.t == C_STOP || c.t == C_ESTOP)) {
      isrTrigPin = -1; abortMotion(); setMsg("homing cancelled"); return false;
    }
    if (mode == 1 && isrTrigHit) { hit = true; break; }
    if (mode == 2) {
      int32_t cx, cy; rawCart(cx, cy);
      float moved = axis == 0 ? fabsf((cx - sx) / g.stepsPerMmX) : fabsf((cy - sy) / g.stepsPerMmY);
      if (moved > ignoreMm && !motionIdle()) {
        bool stall = false;
        for (int i = 0; i < 3; i++) {
          bool involved = cfg.coreXY ? i < 2 : (i == axis || (axis == 1 && i == 2 && motorUsed(2)));
          if (!involved) continue;
          uint32_t sg;
          if (tmcRead(TMC_ADDR[i], TMC_SG_RESULT, sg) && sg < cfg.sgThreshold) stall = true;
        }
        lowReads = stall ? lowReads + 1 : 0;
        if (lowReads >= 2) { abortMotion(); hit = true; return true; }
      }
    }
    if (motionIdle()) break;
    vTaskDelay(1);
  }
  isrTrigPin = -1;
  if (hit) { abortMotion(); }
  return true;
}

static bool homeAxis(int axis) {
  const char *nm = axis == 0 ? "X" : "Y";
  bool hit;
  if (cfg.homeMode == HOME_SWITCH) {
    if (swPressed(axis)) {                         // already on the switch: step off it first
      if (!homeMove(axis, cfg.homeBackoff * 2, cfg.homeSpeed, 0, hit)) return false;
      if (swPressed(axis)) { setMsg("%s switch reads pressed after backing off: wiring or NO/NC setting", nm); return false; }
    }
    if (!homeMove(axis, -homeDist(axis), cfg.homeSpeed, 1, hit)) return false;
    if (!hit) { setMsg("%s switch never triggered (check the switch on IO%d)", nm, PIN_SW[axis]); return false; }
    if (!homeMove(axis, cfg.homeBackoff, cfg.homeSpeed, 0, hit)) return false;
    if (!homeMove(axis, -(cfg.homeBackoff + 2), cfg.homeSpeed / 5, 1, hit)) return false;
    if (!hit) { setMsg("%s switch missed on the slow touch", nm); return false; }
  } else {
    if (!homeMove(axis, -homeDist(axis), cfg.homeSpeed, 2, hit)) return false;
    if (!hit) { setMsg("%s: no stall detected -- raise the StallGuard threshold (run 'SG test')", nm); return false; }
  }
  if (!homeMove(axis, cfg.homeBackoff, cfg.homeSpeed, 0, hit)) return false;
  int32_t x, y; rawCart(x, y);
  if (axis == 0) originX = x; else originY = y;
  return true;
}

int32_t homeRawX = 0, homeRawY = 0;       // where homing found (0,0) before the area offset
bool haveHome = false;

static void doHome() {
  penSet(false);
  if (cfg.homeMode == HOME_MANUAL) {
    int32_t x, y; rawCart(x, y);
    originX = x; originY = y; homed = true;
    setMsg("origin set here (manual)");
    return;
  }
  motorsEnable(true);
  state = ST_HOMING;
  if (cfg.homeMode == HOME_STALL) tmcSetCurrent(cfg.homeCurrent);
  setMsg("homing...");
  bool okX = homeAxis(0);
  bool okY = okX && homeAxis(1);
  if (cfg.homeMode == HOME_STALL) tmcSetCurrent(cfg.runCurrent);
  homed = okX && okY;
  if (homed) {                     // the usable area starts where it was marked, relative to home
    homeRawX = originX; homeRawY = originY;
    haveHome = true;
    originX += (int32_t)lroundf(cfg.areaOffX * geo().stepsPerMmX);
    originY += (int32_t)lroundf(cfg.areaOffY * geo().stepsPerMmY);
  }
  state = homed ? ST_IDLE : ST_ERROR;
  if (homed) setMsg("homed (%s)", cfg.homeMode == HOME_SWITCH ? "switches" : "StallGuard");
}

// Move back and forth at homing speed and current, report SG_RESULT while
// running free. A good threshold is about half of the minimum.
static void sgTest() {
  motorsEnable(true);
  tmcSetCurrent(cfg.homeCurrent);
  char out[110] = "";
  for (int axis = 0; axis < 2; axis++) {
    uint32_t mn = 1023, mx = 0, sum = 0, n = 0;
    float len = min(30.0f, (axis == 0 ? cfg.maxX : cfg.maxY) / 3);
    for (int dir = 1; dir >= -1; dir -= 2) {
      PlotterCfg g = geo();
      int32_t x = planner.posX, y = planner.posY;
      if (axis == 0) x += (int32_t)lroundf(dir * len * g.stepsPerMmX);
      else           y += (int32_t)lroundf(dir * len * g.stepsPerMmY);
      planner.add(g, mcfg, x, y, cfg.homeSpeed, cfg.accel);
      uint32_t t0 = millis();
      while (!motionIdle()) {
        planner.generate(ring, mcfg);
        float el = (float)(millis() - t0);
        if (el > 300 && el < len / cfg.homeSpeed * 1000.0f - 100.0f) {
          int m = cfg.coreXY ? 0 : axis;
          uint32_t sg;
          if (tmcRead(TMC_ADDR[m], TMC_SG_RESULT, sg)) { mn = min(mn, sg); mx = max(mx, sg); sum += sg; n++; }
        }
        vTaskDelay(1);
      }
    }
    char part[56];
    if (n) snprintf(part, sizeof(part), "%s min %u avg %u -> threshold ~%u. ", axis ? "Y" : "X",
                    (unsigned)mn, (unsigned)(sum / n), (unsigned)(mn / 2));
    else   snprintf(part, sizeof(part), "%s: no readings (too short/slow?). ", axis ? "Y" : "X");
    strncat(out, part, sizeof(out) - strlen(out) - 1);
  }
  tmcSetCurrent(cfg.runCurrent);
  setMsg("SG %s", out);
}

// ============================================================== motion task
static void motionTask(void *) {
  bool pending = false, eof = false;
  bool deferred = false, haveSkip = false, pendSyn = false;    // "Start from point N"
  uint32_t skipLeft = 0;
  float dfx = 0, dfy = 0, skx = 0, sky = 0; int dfpen = 0;
  float px = 0, py = 0; int ppen = 0;
  uint32_t idleSince = millis(), lastPoll = 0;
  char line[64];

  for (;;) {
    Cmd c;
    while (xQueueReceive(cmdQ, &c, 0) == pdTRUE) {
      bool ready = (state == ST_IDLE || state == ST_DONE || state == ST_ERROR);   // no job/homing running
      bool idle = ready && motionIdle();
      switch (c.t) {
        case C_START:
          if (!idle) break;
          if (!tmcSetupAll()) { state = ST_ERROR; setMsg("driver not answering over UART -- see Drivers; not starting"); break; }
          scanJob();
          if (!job.open(JOB_PATH) || !jobTotal) { setMsg("no job uploaded"); break; }
          motorsEnable(true);
          jobDone = 0; pending = false; eof = false; deferred = false; pendSyn = false;
          jobFrom = (uint32_t)c.a < jobTotal ? (uint32_t)c.a : 0;
          skipLeft = jobFrom; haveSkip = false;
          jobStartMs = millis();
          rtcMagic = RTC_MAGIC; rtcJobDone = jobFrom; rtcJobTotal = jobTotal;
          state = ST_RUNNING;
          if (jobFrom) setMsg("running from point %u of %u", jobFrom, jobTotal);
          else setMsg(homed ? "running, about %.0f min" : "running (origin not set: drawing from where the pen is)", jobEstS / 60);
          break;
        case C_PAUSE:  if (state == ST_RUNNING) { state = ST_PAUSING; setMsg("pausing"); } break;
        case C_RESUME: if (state == ST_PAUSED) { state = ST_RUNNING; setMsg("running"); } break;
        case C_STOP:
          if (state == ST_RUNNING || state == ST_PAUSING || state == ST_PAUSED) { state = ST_STOPPING; setMsg("stopping"); }
          else if (state == ST_HOMING) { abortMotion(); state = ST_IDLE; setMsg("stopped"); }
          break;
        case C_ESTOP:
          {
            bool wasJob = state == ST_RUNNING || state == ST_PAUSING || state == ST_PAUSED || state == ST_STOPPING;
            uint32_t at = jobDone > PC_PLAN ? jobDone - PC_PLAN : 0;   // queued moves were dropped
            abortMotion(); job.close(); pending = false; rtcMagic = 0;
            servoWriteUs(cfg.penUpUs); penIsDown = false;
            motorsEnable(false);
            state = ST_IDLE;
            if (wasJob) setMsg("EMERGENCY STOP near point %u of %u: motors off, position lost -- home, then Start from %u", at, jobTotal, at);
            else setMsg("EMERGENCY STOP: motors off, position lost -- home again");
          }
          break;
        case C_HOME:   if (idle) doHome(); break;
        case C_ORIGIN: if (idle) { int32_t x, y; rawCart(x, y); originX = x; originY = y; homed = true; setMsg("origin set here"); } break;
        case C_JOG:                  // accepted while a previous jog still runs: adds to its end
          if (ready) {
            liftForMove();
            motorsEnable(true);
            queueMoveMm(planEndXmm() + c.a, planEndYmm() + c.b, cfg.travelSpeed, homed);
          }
          break;
        case C_GOTO:
          if (ready) {
            if (penIsDown) { bool a = cfg.autoLift; cfg.autoLift = true; liftForMove(); cfg.autoLift = a; }
            motorsEnable(true);
            queueMoveMm(c.a, c.b, cfg.travelSpeed, homed);
          }
          break;
        case C_MARK:
          if (idle && c.a >= 0 && c.a < 4) {
            int k = (int)c.a;
            static const char *nm[4] = {"bottom-left", "bottom-right", "top-right", "top-left"};
            cfg.cornerX[k] = posXmm(); cfg.cornerY[k] = posYmm();
            cfg.cornerMask |= (uint8_t)(1u << k);
            updatePaper(); saveCfg(); scanJob();
            if (paper.ok)
              setMsg("paper %.1f x %.1f mm, tilted %.2f deg, corners within %.2f mm of a rectangle%s",
                     paper.W, paper.H, atan2f(paper.s, paper.c) * 57.2958f, paper.rms,
                     paper.rms > 1.5f ? " -- CHECK the marks" : "");
            else setMsg("%s corner marked at %.1f, %.1f%s", nm[k], cfg.cornerX[k], cfg.cornerY[k],
                        homed ? "" : " (origin not set: marks only hold until power-off)");
          }
          break;
        case C_TRACE:                // pen up around the marked sheet, to check it by eye
          if (idle && paper.ok) {
            penSet(false); motorsEnable(true);
            for (int k = 0; k <= 4; k++) {
              float mx, my;
              pc_paperToMachine(paper, (k == 1 || k == 2) ? paper.W : 0, (k == 2 || k == 3) ? paper.H : 0, mx, my);
              queueMoveMm(mx, my, cfg.travelSpeed, homed);
            }
          }
          break;
        case C_PENADJ:               // Z: nudge the pen-down position, applied and saved at once
          if (idle) {
            int v = (int)cfg.penDownUs + (int)c.a;
            cfg.penDownUs = (uint16_t)(v < 500 ? 500 : (v > 2500 ? 2500 : v));
            if (penIsDown) servoWriteUs(cfg.penDownUs);
            saveCfg();
            setMsg("pen-down position %u us", cfg.penDownUs);
          }
          break;
        case C_PAPERCLR:
          if (idle) { cfg.cornerMask = 0; updatePaper(); saveCfg(); scanJob(); setMsg("paper marks cleared"); }
          break;
        case C_PEN:    if (idle) penSet(!penIsDown); break;
        case C_PENSET: if (idle) { relowerPending = false; penSet(c.a != 0); } break;
        case C_FRAME:                // pen up around the job's extent, where it will really be drawn
          if (idle && jobTotal) {
            penSet(false); motorsEnable(true);
            const float fx[5] = {frameX0, frameX1, frameX1, frameX0, frameX0};
            const float fy[5] = {frameY0, frameY0, frameY1, frameY1, frameY0};
            for (int k = 0; k < 5; k++) {
              float mx = fx[k], my = fy[k];
              if (paperActive()) pc_paperToMachine(paper, fx[k], fy[k], mx, my);
              queueMoveMm(mx, my, cfg.travelSpeed, homed);
            }
            setMsg("framing the job: %.0f x %.0f mm", frameX1 - frameX0, frameY1 - frameY0);
          }
          break;
        case C_SERVO:                // calibration: move the servo itself, relative (b=0) or absolute (b=1)
          if (idle) {
            servoWriteUs(zClamp(c.b != 0 ? (int)c.a : (int)servoUs + (int)c.a));
            setMsg("servo %u us%s", servoUs, cfg.zLock && (servoUs == cfg.zMin || servoUs == cfg.zMax) ? " (at the locked limit)" : "");
          }
          break;
        case C_ZSET:                 // a = 1: this is DOWN (touching), 0: this is UP (clear)
          if (idle) {
            if (c.a != 0) { cfg.penDownUs = servoUs; penIsDown = true; }
            else          { cfg.penUpUs = servoUs;   penIsDown = false; }
            saveCfg();
            setMsg("pen %s = %u us%s", c.a != 0 ? "DOWN" : "UP", servoUs,
                   cfg.penUpUs == cfg.penDownUs ? " -- up and down are the same position!" : "");
          }
          break;
        case C_ZLOCK:
          if (idle) {
            if (c.a != 0) {
              if (cfg.penUpUs == cfg.penDownUs) { setMsg("calibrate DOWN and UP first"); break; }
              // the range is exactly the two calibrated positions: the servo can
              // never be told to push past the paper or past the up stop
              cfg.zMin = min(cfg.penUpUs, cfg.penDownUs); cfg.zMax = max(cfg.penUpUs, cfg.penDownUs);
              cfg.zLock = true;
              setMsg("Z locked to %u..%u us", cfg.zMin, cfg.zMax);
            } else { cfg.zLock = false; setMsg("Z unlocked: the full servo range is available"); }
            saveCfg();
          }
          break;
        case C_AREA:                 // a = 0: usable area bottom-left (origin) here, 1: top-right (size) here
          if (idle) {
            if (c.a == 0) {
              int32_t x, y; rawCart(x, y);
              if (haveHome && cfg.homeMode != HOME_MANUAL) {
                cfg.areaOffX = (x - homeRawX) / geo().stepsPerMmX;
                cfg.areaOffY = (y - homeRawY) / geo().stepsPerMmY;
              }
              // the paper marks were relative to the old origin: keep them where they are on the bed
              float dx = (x - originX) / geo().stepsPerMmX, dy = (y - originY) / geo().stepsPerMmY;
              for (int k = 0; k < 4; k++) { cfg.cornerX[k] -= dx; cfg.cornerY[k] -= dy; }
              originX = x; originY = y; homed = true;
              updatePaper(); saveCfg();
              setMsg("usable area starts here (%s)", haveHome && cfg.homeMode != HOME_MANUAL
                     ? "remembered relative to home" : "manual homing: set it again after power-off");
            } else {
              float w = posXmm(), h = posYmm();
              if (!homed || w < 10 || h < 10) { setMsg("mark the bottom-left first, then move up and right of it"); break; }
              cfg.maxX = w; cfg.maxY = h;
              saveCfg(); scanJob();
              setMsg("usable area %.1f x %.1f mm", w, h);
            }
          }
          break;
        case C_OFF:    if (idle) { motorsEnable(false); setMsg("motors off: push the head by hand, then 'Set origin'"); } break;
        case C_APPLY:  if (idle) { applyMotionCfg(); tmcSetupAll(); servoWriteUs(penIsDown ? cfg.penDownUs : cfg.penUpUs); setMsg("settings applied"); } break;
        case C_SGTEST: if (idle) { state = ST_HOMING; sgTest(); state = ST_IDLE; } break;
      }
    }

    // ---- job runner
    if (state == ST_RUNNING) {
      while (!planner.full()) {
        if (!pending) {
          if (deferred) { px = dfx; py = dfy; ppen = dfpen; deferred = false; pending = true; }
          else {
            if (!job.line(line, sizeof(line))) { eof = true; break; }
            float x, y, sx, sy;
            if (!pc_parsePoint(line, x, y, ppen)) continue;
            jobPoint(x, y, sx, sy, px, py);   // incl. the marked paper: one rigid rotation + shift
            if (skipLeft) { skipLeft--; jobDone = jobDone + 1; skx = px; sky = py; haveSkip = true; continue; }
            if (haveSkip) {               // resuming: travel (pen up) to where the skipped part ended
              haveSkip = false;
              dfx = px; dfy = py; dfpen = ppen; deferred = true;
              px = skx; py = sky; ppen = 0; pendSyn = true;
            }
            pending = true;
          }
        }
        bool wantDown = ppen == 1;
        if (wantDown != penIsDown) {
          if (!motionIdle()) break;   // finish the stroke (the planner brings it to rest) first
          penSet(wantDown);
        }
        if (!queueMoveMm(px, py, wantDown ? cfg.drawSpeed : cfg.travelSpeed, true)) break;   // retried next pass
        pending = false;
        if (pendSyn) pendSyn = false;      // the travel to the resume point is not a job point
        else { jobDone = jobDone + 1; rtcJobDone = jobDone; }
      }
      if (eof && !pending && !deferred && motionIdle()) {
        job.close(); penSet(false); rtcMagic = 0;
        state = ST_DONE;
        setMsg("finished %u points in %.1f min", jobTotal, (millis() - jobStartMs) / 60000.0f);
        if (cfg.park == 1) queueMoveMm(0, 0, cfg.travelSpeed, homed);
        else if (cfg.park == 2) queueMoveMm(cfg.maxX, cfg.maxY, cfg.travelSpeed, homed);
      }
    } else if ((state == ST_PAUSING || state == ST_STOPPING) && motionIdle()) {
      penSet(false);
      if (state == ST_PAUSING) { state = ST_PAUSED; setMsg("paused at point %u of %u", jobDone, jobTotal); }
      else {
        job.close(); pending = false; deferred = false; rtcMagic = 0; state = ST_IDLE;
        setMsg("stopped at point %u of %u (Start from %u continues there)", jobDone, jobTotal, jobDone);
      }
    } else if (state == ST_PAUSED) {
      // resume puts the pen back down itself when the next point is a draw
    }

    planner.generate(ring, mcfg);

    if (relowerPending && motionIdle() && (state == ST_IDLE || state == ST_DONE || state == ST_ERROR)) {
      relowerPending = false;
      penSet(true);
    }

    // ---- housekeeping while idle
    bool idleNow = (state == ST_IDLE || state == ST_DONE || state == ST_ERROR) && motionIdle();
    if (!idleNow) idleSince = millis();
    if (idleNow && millis() - lastPoll > 2000) { lastPoll = millis(); tmcPollStatus(); }
    if (idleNow && cfg.idleOffS && motorsOn && millis() - idleSince > cfg.idleOffS * 1000UL) motorsEnable(false);

    vTaskDelay(1);
  }
}

// ============================================================== config I/O
static void loadCfg() {
  prefs.begin("vbsm2", true);
  if (prefs.getBytesLength("cfg") == sizeof(Config)) prefs.getBytes("cfg", &cfg, sizeof(Config));
  prefs.end();
}
static void saveCfg() {
  prefs.begin("vbsm2", false);
  prefs.putBytes("cfg", &cfg, sizeof(Config));
  prefs.end();
}

// Minimal JSON value pluck -- the page sends a flat object of numbers/bools.
static bool jNum(const String &s, const char *key, float &out) {
  String k = String("\"") + key + "\"";
  int i = s.indexOf(k);
  if (i < 0) return false;
  i = s.indexOf(':', i + k.length());
  if (i < 0) return false;
  i++;
  while (i < (int)s.length() && s[i] == ' ') i++;
  if (s.startsWith("true", i))  { out = 1; return true; }
  if (s.startsWith("false", i)) { out = 0; return true; }
  out = s.substring(i).toFloat();
  return true;
}

// One table drives GET and POST /config so the two can never disagree.
struct Field { const char *key; char type; void *p; float lo, hi; };
static const Field FIELDS[] = {
  {"maxX", 'f', &cfg.maxX, 10, 2000}, {"maxY", 'f', &cfg.maxY, 10, 2000},
  {"mmPerRevX", 'f', &cfg.mmPerRevX, 0.5, 500}, {"mmPerRevY", 'f', &cfg.mmPerRevY, 0.5, 500},
  {"microsteps", 'u', &cfg.microsteps, 1, 256}, {"motorSteps", 'u', &cfg.motorSteps, 24, 400},
  {"coreXY", 'b', &cfg.coreXY, 0, 1}, {"motor3", 'c', &cfg.motor3, 0, 1},
  {"invX", 'b', &cfg.invX, 0, 1}, {"invY", 'b', &cfg.invY, 0, 1}, {"inv3", 'b', &cfg.inv3, 0, 1},
  {"drawSpeed", 'f', &cfg.drawSpeed, 1, 500}, {"travelSpeed", 'f', &cfg.travelSpeed, 1, 500},
  {"accel", 'f', &cfg.accel, 50, 20000}, {"junctionDev", 'f', &cfg.junctionDev, 0.001, 1},
  {"keepCoords", 'b', &cfg.keepCoords, 0, 1}, {"autoFit", 'b', &cfg.autoFit, 0, 1}, {"offX", 'f', &cfg.offX, 0, 2000}, {"offY", 'f', &cfg.offY, 0, 2000},
  {"penUpUs", 'u', &cfg.penUpUs, 500, 2500}, {"penDownUs", 'u', &cfg.penDownUs, 500, 2500},
  {"penSettleMs", 'u', &cfg.penSettleMs, 0, 2000},
  {"runCurrent", 'f', &cfg.runCurrent, 0.1, 1.4}, {"holdFrac", 'f', &cfg.holdFrac, 0, 1},
  {"idleOffS", 'u', &cfg.idleOffS, 0, 3600},
  {"homeMode", 'c', &cfg.homeMode, 0, 2}, {"homeSpeed", 'f', &cfg.homeSpeed, 1, 200},
  {"homeBackoff", 'f', &cfg.homeBackoff, 0.5, 20}, {"homeCurrent", 'f', &cfg.homeCurrent, 0.1, 1.4},
  {"switchNC", 'b', &cfg.switchNC, 0, 1}, {"sgThreshold", 'u', &cfg.sgThreshold, 0, 510},
  {"usePaper", 'b', &cfg.usePaper, 0, 1},
  {"autoLift", 'b', &cfg.autoLift, 0, 1}, {"relower", 'b', &cfg.relower, 0, 1}, {"park", 'c', &cfg.park, 0, 2},
  {"zLock", 'b', &cfg.zLock, 0, 1}, {"zMin", 'u', &cfg.zMin, 500, 2500}, {"zMax", 'u', &cfg.zMax, 500, 2500},
};

static void handleGetConfig() {
  String j = "{";
  for (const Field &f : FIELDS) {
    j += "\""; j += f.key; j += "\":";
    switch (f.type) {
      case 'f': j += String(*(float *)f.p, 3); break;
      case 'u': j += String(*(uint16_t *)f.p); break;
      case 'c': j += String(*(uint8_t *)f.p); break;
      case 'b': j += (*(bool *)f.p) ? "true" : "false"; break;
    }
    j += ",";
  }
  j += "\"stepsPerMmX\":" + String(geo().stepsPerMmX, 3) + ",\"stepsPerMmY\":" + String(geo().stepsPerMmY, 3) + "}";
  server.send(200, "application/json", j);
}

static bool busy() { return !(state == ST_IDLE || state == ST_DONE || state == ST_ERROR) || !motionIdle(); }

static void handleSetConfig() {
  if (busy()) { server.send(409, "text/plain", "busy"); return; }
  String b = server.arg("plain");
  for (const Field &f : FIELDS) {
    float v;
    if (!jNum(b, f.key, v) || v < f.lo || v > f.hi) continue;
    switch (f.type) {
      case 'f': *(float *)f.p = v; break;
      case 'u': *(uint16_t *)f.p = (uint16_t)lroundf(v); break;
      case 'c': *(uint8_t *)f.p = (uint8_t)lroundf(v); break;
      case 'b': *(bool *)f.p = v != 0; break;
    }
  }
  if (cfg.zLock) {                 // typed pen positions cannot leave the locked range either
    cfg.penUpUs = zClamp(cfg.penUpUs); cfg.penDownUs = zClamp(cfg.penDownUs);
  }
  saveCfg();
  scanJob();
  post(C_APPLY);
  server.send(200, "application/json", "{\"msg\":\"saved\"}");
}

// ============================================================== HTTP
static const char *stateName() {
  switch (state) {
    case ST_RUNNING: return "running";
    case ST_PAUSING: return "pausing";
    case ST_PAUSED:  return "paused";
    case ST_STOPPING:return "stopping";
    case ST_HOMING:  return "homing";
    case ST_DONE:    return "done";
    case ST_ERROR:   return "error";
    default:         return motionIdle() ? "idle" : "moving";
  }
}

static String jsonEsc(const String &s) { String o = s; o.replace("\\", "\\\\"); o.replace("\"", "'"); return o; }

static void handleStatus() {
  String j = "{";
  j += "\"state\":\"" + String(stateName()) + "\",";
  j += "\"x\":" + String(posXmm(), 2) + ",\"y\":" + String(posYmm(), 2) + ",";
  j += "\"pen\":" + String(penIsDown ? 1 : 0) + ",";
  j += "\"done\":" + String(jobDone) + ",\"total\":" + String(jobTotal) + ",";
  j += "\"scale\":" + String(jobScale, 3) + ",";
  j += "\"homed\":" + String(homed ? "true" : "false") + ",";
  j += "\"motors\":" + String(motorsOn ? "true" : "false") + ",";
  j += "\"sw\":[" + String(swPressed(0)) + "," + String(swPressed(1)) + "," + String(swPressed(2)) + "],";
  j += "\"drv\":[\"" + String(drvState[0]) + "\",\"" + String(drvState[1]) + "\",\"" + String(drvState[2]) + "\"],";
  j += "\"paper\":{\"ok\":" + String(paper.ok ? "true" : "false") + ",\"use\":" + String(cfg.usePaper ? "true" : "false")
     + ",\"mask\":" + String(cfg.cornerMask) + ",\"W\":" + String(paper.W, 1) + ",\"H\":" + String(paper.H, 1)
     + ",\"deg\":" + String(atan2f(paper.s, paper.c) * 57.2958f, 2) + ",\"rms\":" + String(paper.rms, 2)
     + ",\"c\":" + String(paper.c, 6) + ",\"s\":" + String(paper.s, 6)
     + ",\"tx\":" + String(paper.tx, 2) + ",\"ty\":" + String(paper.ty, 2) + ",\"corners\":[";
  for (int k = 0; k < 4; k++) j += String(k ? "," : "") + "[" + String(cfg.cornerX[k], 2) + "," + String(cfg.cornerY[k], 2) + "]";
  j += "]},";
  bool st = stationUrl.length() && millis() - stationSeen < 30000;
  j += "\"station\":\"" + (st ? jsonEsc(stationUrl) : String("")) + "\",";
  j += "\"servo\":" + String(servoUs) + ",";
  j += "\"est\":" + String(jobEstS, 0) + ",\"outside\":" + String(jobOutside) + ",\"lifts\":" + String(jobLifts)
     + ",\"drawMm\":" + String(jobDrawMm, 0) + ",\"travelMm\":" + String(jobTravelMm, 0) + ",";
  bool active = state == ST_RUNNING || state == ST_PAUSING || state == ST_PAUSED || state == ST_STOPPING;
  j += "\"elapsed\":" + String(active ? (millis() - jobStartMs) / 1000 : 0) + ",\"from\":" + String(jobFrom) + ",";
  j += "\"msg\":\"" + jsonEsc(getMsg()) + "\"}";
  server.send(200, "application/json", j);
}

static bool otaRejected = false;
static File uploadFile;
static bool uploadRejected = false;
static void handleUploadData() {
  HTTPUpload &u = server.upload();
  if (u.status == UPLOAD_FILE_START) {
    uploadRejected = busy() || state == ST_PAUSED;
    if (!uploadRejected) uploadFile = LittleFS.open(JOB_PATH, "w");
  } else if (u.status == UPLOAD_FILE_WRITE) {
    if (uploadFile) uploadFile.write(u.buf, u.currentSize);
  } else if (u.status == UPLOAD_FILE_END || u.status == UPLOAD_FILE_ABORTED) {
    if (uploadFile) uploadFile.close();
  }
}
static void handleUploadDone() {
  if (uploadRejected) { server.send(409, "text/plain", "busy"); return; }
  scanJob();
  if (state == ST_DONE || state == ST_ERROR) state = ST_IDLE;
  String m = String(jobTotal) + " points";
  if (jobScale < 0.999f) m += ", scaled to " + String(jobScale * 100.0f, 0) + "% to fit";
  setMsg("%s", m.c_str());
  server.send(200, "application/json", "{\"msg\":\"" + m + "\"}");
}

static void handleJob() {
  File f = LittleFS.open(JOB_PATH, "r");
  if (!f) { server.send(404, "text/plain", ""); return; }
  server.streamFile(f, "text/plain");
  f.close();
}

static void ok(const char *m = "ok") { server.send(200, "application/json", String("{\"msg\":\"") + m + "\"}"); }
static void needIdle(CmdType t) {
  if (busy()) { server.send(409, "text/plain", "busy"); return; }
  post(t); ok();
}

static void handleWifi() {
  String ssid = server.arg("ssid"), pass = server.arg("pass");
  prefs.begin("vbsm2", false);
  prefs.putString("ssid", ssid);
  prefs.putString("pass", pass);
  prefs.end();
  ok(ssid.length() ? "saved, rebooting onto the network" : "cleared, rebooting as access point");
  delay(500);
  ESP.restart();
}

static void startWifi() {
  prefs.begin("vbsm2", true);
  String ssid = prefs.getString("ssid", WIFI_SSID), pass = prefs.getString("pass", WIFI_PASS);
  prefs.end();
  WiFi.setHostname(HOSTNAME);
  if (ssid.length()) {
    WiFi.mode(WIFI_STA);
    WiFi.begin(ssid.c_str(), pass.c_str());
    Serial.printf("[VBSM] joining %s", ssid.c_str());
    uint32_t t0 = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) { delay(400); Serial.print('.'); }
    Serial.println();
  }
  if (WiFi.status() == WL_CONNECTED) {
    WiFi.setSleep(false);            // modem sleep adds 100+ ms to every request
    Serial.print("[VBSM] open http://"); Serial.print(WiFi.localIP());
    Serial.printf("  or http://%s.local\n", HOSTNAME);
  } else {
    // A machine with no network, or a typo'd password, is still fully usable.
    WiFi.mode(WIFI_AP);
    WiFi.softAP(AP_SSID, AP_PASS);
    Serial.printf("[VBSM] access point \"%s\" (password %s) -> http://", AP_SSID, AP_PASS);
    Serial.println(WiFi.softAPIP());
  }
  MDNS.begin(HOSTNAME);
  MDNS.addService("http", "tcp", 80);
}

void setup() {
  msgLock = xSemaphoreCreateMutex();
  // Drivers off before anything else (the 10k pull-up already holds EN high).
  pinMode(PIN_EN, OUTPUT); digitalWrite(PIN_EN, HIGH);
  for (int i = 0; i < 3; i++) {
    pinMode(PIN_STEP[i], OUTPUT); digitalWrite(PIN_STEP[i], LOW);
    pinMode(PIN_DIR[i], OUTPUT);  digitalWrite(PIN_DIR[i], LOW);
    pinBits(PIN_STEP[i], stepBits0[i], stepBits1[i]);
    pinBits(PIN_DIR[i], dirBits0[i], dirBits1[i]);
  }
  // The board has 10k
  // pull-ups on all three switch lines, so plain INPUT everywhere.
  for (int i = 0; i < 3; i++) pinMode(PIN_SW[i], INPUT);

  Serial.begin(115200);
  delay(200);
  Serial.println("\n[VBSM] plotter booting");

  loadCfg();
  applyMotionCfg();
  updatePaper();
  ledcAttach(PIN_SERVO, 50, 16);
  servoWriteUs(cfg.penUpUs);
  penIsDown = false;

  TMC.begin(115200, SERIAL_8N1, PIN_TMC_RX, PIN_TMC_TX);
  if (!LittleFS.begin(true)) Serial.println("[VBSM] LittleFS mount failed");
  scanJob();

  // Step interrupt on this core (1), same core as the motion task.
  hw_timer_t *tmr = timerBegin(1000000);
  timerAttachInterrupt(tmr, &onStepTick);
  timerAlarm(tmr, 1000000 / TICK_HZ, true, 0);

  cmdQ = xQueueCreate(16, sizeof(Cmd));
  planner.reset(0, 0);
  setMsg("boot: firmware %s, last reset: %s", FW_VERSION, resetReason());
  if (esp_reset_reason() != ESP_RST_POWERON && rtcMagic == RTC_MAGIC && rtcJobDone < rtcJobTotal)
    setMsg("a job was cut off by that reset at point %u of %u: home, then Start from %u",
           (unsigned)rtcJobDone, (unsigned)rtcJobTotal, (unsigned)(rtcJobDone > PC_PLAN ? rtcJobDone - PC_PLAN : 0));
  rtcMagic = 0;
  bool drv = tmcSetupAll();
  setMsg(drv ? "ready" : "ready -- a driver is not answering (12 V on? driver seated?)");
  xTaskCreatePinnedToCore(motionTask, "motion", 8192, nullptr, 5, nullptr, 1);

  startWifi();

  server.on("/", HTTP_GET, []() { server.send_P(200, "text/html", INDEX_HTML); });
  server.on("/status", HTTP_GET, handleStatus);
  server.on("/job", HTTP_GET, handleJob);
  server.on("/config", HTTP_GET, handleGetConfig);
  server.on("/config", HTTP_POST, handleSetConfig);
  server.on("/upload", HTTP_POST, handleUploadDone, handleUploadData);
  server.on("/start",  HTTP_POST, []() {
    if (busy()) { server.send(409, "text/plain", "busy"); return; }
    bool force = server.arg("force") == "1";
    uint32_t from = (uint32_t)server.arg("from").toInt();
    // Things that would ruin the sheet, asked about BEFORE moving: the page shows
    // "confirm:" messages as a yes/no question and resends with force=1.
    if (!force && jobOutside)
      { server.send(409, "text/plain", "confirm:" + String(jobOutside) + " points are outside the work area and would be squashed against its edge. Plot anyway?"); return; }
    if (!force && paperActive() && !homed)
      { server.send(409, "text/plain", "confirm:The paper marks are measured from the origin, which is not set since power-up (Home first). Plot anyway?"); return; }
    post(C_START, (float)from); ok();
  });
  server.on("/frame", HTTP_POST, []() { needIdle(C_FRAME); });
  server.on("/diag", HTTP_GET, []() {
    String j = "{\"fw\":\"" + String(FW_VERSION) + " (" + __DATE__ + " " + __TIME__ + ")\"";
    j += ",\"uptime\":" + String(millis() / 1000);
    j += ",\"reset\":\"" + String(resetReason()) + "\"";
    j += ",\"heap\":" + String(ESP.getFreeHeap()) + ",\"heapMin\":" + String(ESP.getMinFreeHeap());
    bool sta = WiFi.getMode() == WIFI_STA;
    j += ",\"wifi\":\"" + String(sta ? "network " + jsonEsc(WiFi.SSID()) : String("own access point")) + "\"";
    j += ",\"ip\":\"" + (sta ? WiFi.localIP() : WiFi.softAPIP()).toString() + "\"";
    j += ",\"rssi\":" + String(sta ? WiFi.RSSI() : 0);
    j += ",\"fs\":\"" + String(LittleFS.usedBytes() / 1024) + "/" + String(LittleFS.totalBytes() / 1024) + " kB\"";
    j += ",\"log\":[";
    lockMsg();
    uint32_t n = logCount < (uint32_t)LOG_N ? logCount : (uint32_t)LOG_N;
    String lg;
    for (uint32_t i = logCount - n; i < logCount; i++) {
      const LogEntry &e = logBuf[i % LOG_N];
      lg += String(i == logCount - n ? "" : ",") + "[" + String(e.ms / 1000) + ",\"" + jsonEsc(String(e.t)) + "\"]";
    }
    unlockMsg();
    j += lg + "]}";
    server.send(200, "application/json", j);
  });
  server.on("/factory", HTTP_POST, []() {    // settings back to defaults; WiFi and the job are kept
    if (busy()) { server.send(409, "text/plain", "busy"); return; }
    prefs.begin("vbsm2", false); prefs.remove("cfg"); prefs.end();
    ok("settings reset, rebooting"); delay(500); ESP.restart();
  });
  // Firmware update over WiFi: POST the .bin that arduino-cli compile writes.
  server.on("/update", HTTP_POST, []() {
    bool good = !otaRejected && !Update.hasError();
    server.send(good ? 200 : 500, "text/plain", good ? "updated, rebooting" : (otaRejected ? "busy" : Update.errorString()));
    if (good) { delay(500); ESP.restart(); }
  }, []() {
    HTTPUpload &u = server.upload();
    if (u.status == UPLOAD_FILE_START) {
      otaRejected = busy();
      if (otaRejected) return;
      setMsg("firmware update: receiving %s", u.filename.c_str());
      Update.begin(UPDATE_SIZE_UNKNOWN);
    } else if (u.status == UPLOAD_FILE_WRITE) {
      if (!otaRejected) Update.write(u.buf, u.currentSize);
    } else if (u.status == UPLOAD_FILE_END) {
      if (!otaRejected) {
        if (Update.end(true)) setMsg("firmware update: %u bytes written, rebooting", (unsigned)u.totalSize);
        else setMsg("firmware update FAILED: %s", Update.errorString());
      }
    } else if (u.status == UPLOAD_FILE_ABORTED) {
      Update.abort(); setMsg("firmware update aborted");
    }
  });
  server.on("/pause",  HTTP_POST, []() { post(C_PAUSE); ok(); });
  server.on("/resume", HTTP_POST, []() { post(C_RESUME); ok(); });
  server.on("/stop",   HTTP_POST, []() { post(C_STOP); ok("stopping"); });
  server.on("/estop",  HTTP_POST, []() { post(C_ESTOP); ok("emergency stop"); });
  server.on("/home",   HTTP_POST, []() { needIdle(C_HOME); });
  server.on("/origin", HTTP_POST, []() { needIdle(C_ORIGIN); });
  server.on("/pen",    HTTP_POST, []() { needIdle(C_PEN); });
  server.on("/motors_off", HTTP_POST, []() { needIdle(C_OFF); });
  server.on("/sgtest", HTTP_POST, []() { needIdle(C_SGTEST); });
  server.on("/jog", HTTP_POST, []() {
    if (!(state == ST_IDLE || state == ST_DONE || state == ST_ERROR)) { server.send(409, "text/plain", "busy"); return; }
    // ?axis=X&mm=5 (old API, used by send_to_plotter.py) or ?dx=..&dy=..
    float dx = server.arg("dx").toFloat(), dy = server.arg("dy").toFloat();
    if (server.hasArg("axis")) { float mm = server.arg("mm").toFloat(); if (server.arg("axis") == "X") dx = mm; else dy = mm; }
    post(C_JOG, dx, dy); ok();
  });
  server.on("/goto", HTTP_POST, []() {
    if (!(state == ST_IDLE || state == ST_DONE || state == ST_ERROR)) { server.send(409, "text/plain", "busy"); return; }
    post(C_GOTO, server.arg("x").toFloat(), server.arg("y").toFloat()); ok();
  });
  server.on("/mark", HTTP_POST, []() {
    if (busy()) { server.send(409, "text/plain", "busy"); return; }
    post(C_MARK, server.arg("i").toFloat()); ok();
  });
  server.on("/trace", HTTP_POST, []() { needIdle(C_TRACE); });
  server.on("/paper_clear", HTTP_POST, []() { needIdle(C_PAPERCLR); });
  server.on("/pen_set", HTTP_POST, []() {      // ?down=1 / ?down=0 : the two pen stages
    if (busy()) { server.send(409, "text/plain", "busy"); return; }
    post(C_PENSET, server.arg("down").toFloat()); ok();
  });
  server.on("/servo", HTTP_POST, []() {        // ?d=+10 (relative) or ?us=1400 (absolute)
    if (busy()) { server.send(409, "text/plain", "busy"); return; }
    if (server.hasArg("us")) post(C_SERVO, server.arg("us").toFloat(), 1);
    else post(C_SERVO, server.arg("d").toFloat(), 0);
    ok();
  });
  server.on("/zset", HTTP_POST, []() {         // ?down=1 : here is DOWN, ?down=0 : here is UP
    if (busy()) { server.send(409, "text/plain", "busy"); return; }
    post(C_ZSET, server.arg("down").toFloat()); ok();
  });
  server.on("/zlock", HTTP_POST, []() {
    if (busy()) { server.send(409, "text/plain", "busy"); return; }
    post(C_ZLOCK, server.arg("on").toFloat()); ok();
  });
  server.on("/area", HTTP_POST, []() {         // ?c=0 bottom-left / ?c=1 top-right
    if (busy()) { server.send(409, "text/plain", "busy"); return; }
    post(C_AREA, server.arg("c").toFloat()); ok();
  });
  server.on("/penadj", HTTP_POST, []() {
    if (busy()) { server.send(409, "text/plain", "busy"); return; }
    post(C_PENADJ, server.arg("d").toFloat()); ok();
  });
  server.on("/station", HTTP_POST, []() {
    String u = server.arg("url");
    if (!validStationUrl(u)) { server.send(400, "text/plain", "bad url"); return; }
    stationUrl = u; stationSeen = millis();
    server.sendHeader("Access-Control-Allow-Origin", "*");
    ok();
  });
  server.on("/wifi", HTTP_POST, handleWifi);
  server.onNotFound([]() { server.send(404, "text/plain", "not found"); });
  server.begin();
  Serial.println("[VBSM] web server up");
}

// USB serial console (115200): a way in when WiFi is not.
static void serialConsole() {
  static char buf[96]; static int n = 0;
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c != '\n' && c != '\r') { if (n < (int)sizeof(buf) - 1) buf[n++] = c; continue; }
    if (!n) continue;
    buf[n] = 0; n = 0;
    String line(buf), cmd = line, arg;
    int sp = line.indexOf(' ');
    if (sp > 0) { cmd = line.substring(0, sp); arg = line.substring(sp + 1); }
    if (cmd == "help") {
      Serial.println("commands: status | log | ip | wifi <ssid> <password> | ap (forget WiFi) | home | estop |\n"
                     "          stop | factory (settings to defaults) | reboot");
    } else if (cmd == "status") {
      Serial.printf("state %s, pos %.2f %.2f, pen %s, motors %s, origin %s, job %u/%u\n", stateName(),
                    posXmm(), posYmm(), penIsDown ? "down" : "up", motorsOn ? "on" : "off", homed ? "set" : "NOT set",
                    (unsigned)jobDone, (unsigned)jobTotal);
      for (int i = 0; i < 3; i++) Serial.printf("driver %d: %s\n", i, drvState[i]);
      Serial.printf("switches X %d Y %d spare %d, servo %u us, firmware %s, last reset %s\n",
                    swPressed(0), swPressed(1), swPressed(2), servoUs, FW_VERSION, resetReason());
    } else if (cmd == "log") {
      lockMsg();
      uint32_t k = logCount < (uint32_t)LOG_N ? logCount : (uint32_t)LOG_N;
      for (uint32_t i = logCount - k; i < logCount; i++) Serial.printf("%6lus  %s\n", (unsigned long)(logBuf[i % LOG_N].ms / 1000), logBuf[i % LOG_N].t);
      unlockMsg();
    } else if (cmd == "ip") {
      Serial.println(WiFi.getMode() == WIFI_STA ? WiFi.localIP() : WiFi.softAPIP());
    } else if (cmd == "wifi" || cmd == "ap") {
      String ssid = cmd == "ap" ? "" : arg, pass;
      int s2 = ssid.indexOf(' ');
      if (s2 > 0) { pass = ssid.substring(s2 + 1); ssid = ssid.substring(0, s2); }
      prefs.begin("vbsm2", false); prefs.putString("ssid", ssid); prefs.putString("pass", pass); prefs.end();
      Serial.println("saved, rebooting"); delay(300); ESP.restart();
    } else if (cmd == "home") post(C_HOME);
    else if (cmd == "estop") post(C_ESTOP);
    else if (cmd == "stop") post(C_STOP);
    else if (cmd == "factory") { prefs.begin("vbsm2", false); prefs.remove("cfg"); prefs.end(); Serial.println("settings reset, rebooting"); delay(300); ESP.restart(); }
    else if (cmd == "reboot") ESP.restart();
    else Serial.println("unknown command; type help");
  }
}

void loop() {
  server.handleClient();
  serialConsole();
  delay(1);
}
