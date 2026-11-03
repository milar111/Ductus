// plotter_core.h -- everything in the firmware that is pure maths.
//
// Deliberately free of Arduino headers so the exact same code compiles and is
// tested on a laptop (firmware/test/). Nothing here touches hardware, time or
// globals. What lives here:
//
//   parsing      one "x,y,pen" line of machine_instructions.txt
//   kinematics   Cartesian / CoreXY, plus a third motor that can copy Y
//   planner      look-ahead motion planner (junction deviation, trapezoids)
//   segments     the planner cut into ~2.5 ms constant-rate slices
//   tick         what the step interrupt does on every timer tick
//   tmc2209      UART datagrams, CRC and the current-scale formula
//
// The step interrupt (vbsm_plotter.ino) calls pc_tick() and does nothing but
// copy its result onto GPIO registers, so a simulation of pc_tick() on the
// host IS a simulation of the motors.
#pragma once

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PC_INLINE static inline __attribute__((always_inline))
// Keeps the compiler from moving segment reads/writes across the ring index.
#define PC_BARRIER() __asm__ __volatile__("" ::: "memory")

// ============================================================== config
enum : uint8_t { PC_MOTOR3_NONE = 0, PC_MOTOR3_COPY_Y = 1 };

struct PlotterCfg {
  float stepsPerMmX = 80.0f;   // 200 full steps * 16 microsteps / 40 mm (GT2, 20 teeth)
  float stepsPerMmY = 80.0f;
  float maxX = 200.0f;         // work area, mm
  float maxY = 200.0f;
  bool  coreXY = false;
  uint8_t motor3 = PC_MOTOR3_NONE;
};

PC_INLINE float pc_clamp(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

// ============================================================== parsing
// Parse one "x,y,pen" line. Returns false for blanks, comments and junk, so the
// caller can simply skip anything that is not a real point.
inline bool pc_parsePoint(const char *s, float &x, float &y, int &pen) {
  while (*s == ' ' || *s == '\t') s++;
  if (*s == '#' || *s == 0 || *s == '\r' || *s == '\n') return false;
  char *e;
  x = strtof(s, &e);   if (e == s || *e != ',') return false;
  s = e + 1;
  y = strtof(s, &e);   if (e == s || *e != ',') return false;
  s = e + 1;
  long p = strtol(s, &e, 10);
  if (e == s) return false;
  pen = (int)p;
  return true;
}

// Uniform scale that makes a w x h job fit inside the work area (1.0 if it
// already fits, or if fitting is disabled).
inline float pc_fitScale(const PlotterCfg &c, float w, float h, bool autoFit) {
  if (!autoFit || (w <= c.maxX && h <= c.maxY)) return 1.0f;
  float sx = w > 0 ? c.maxX / w : 1.0f;
  float sy = h > 0 ? c.maxY / h : 1.0f;
  return sx < sy ? sx : sy;
}

// ============================================================== kinematics
// Cartesian step delta -> motor deltas.
//   Cartesian: A = X,      B = Y
//   CoreXY:    A = X + Y,  B = X - Y
// Motor 3 (C) copies B when it is a second Y motor (a gantry driven on both
// sides); it is never used with CoreXY.
inline void pc_motorDeltas(const PlotterCfg &c, long dx, long dy, long &da, long &db) {
  if (c.coreXY) { da = dx + dy; db = dx - dy; }
  else          { da = dx;      db = dy;      }
}
inline void pc_cartesianFromMotor(const PlotterCfg &c, long a, long b, long &x, long &y) {
  if (c.coreXY) { x = (a + b) / 2; y = (a - b) / 2; }
  else          { x = a;           y = b;           }
}

// ============================================================== segments
// One slice of motion handed to the step interrupt: `steps` events on the
// block's major axis, spread evenly at `inc`/65536 events per tick. The first
// segment of every block also carries the block's Bresenham setup.
struct PcSegment {
  uint32_t steps;
  uint32_t inc;          // Q16 events per tick, 1..65536
  uint32_t abs[3];       // |motor steps| of the block  (newBlock only)
  uint32_t events;       // max(abs)                    (newBlock only)
  uint8_t  dirNeg;       // bit i = motor i moves negative (newBlock only)
  uint8_t  newBlock;
};

// Single-producer (motion task) / single-consumer (step interrupt) ring. The
// indices are only ever written by their own side, so no lock is needed.
static const int PC_RING = 64;
struct PcRing {
  PcSegment seg[PC_RING];
  volatile uint32_t head = 0;   // written by the producer
  volatile uint32_t tail = 0;   // written by the consumer
  // always_inline: the step interrupt must not call out-of-line helpers.
  __attribute__((always_inline)) bool full() const  { return (uint32_t)(head - tail) >= (uint32_t)PC_RING; }
  __attribute__((always_inline)) bool empty() const { return head == tail; }
  __attribute__((always_inline)) uint32_t used() const { return head - tail; }
  __attribute__((always_inline)) PcSegment &slot() { return seg[head % PC_RING]; }
  __attribute__((always_inline)) void push() { PC_BARRIER(); head = head + 1; }
};

// What the interrupt keeps between ticks.
struct PcStepper {
  uint32_t abs[3] = {0, 0, 0};
  uint32_t events = 0;
  int32_t  counter[3] = {0, 0, 0};
  uint8_t  dirNeg = 0;
  uint32_t segLeft = 0;          // events left in the current segment
  uint32_t inc = 0;
  uint32_t phase = 0;
  volatile int32_t pos[3] = {0, 0, 0};  // motor positions, in microsteps
  volatile bool busy = false;    // a segment is being executed
};

// Result of one tick: which STEP lines to pulse, and whether DIR changed (in
// which case nothing is stepped this tick, giving the driver its DIR setup time).
struct PcTickOut { uint8_t stepMask; uint8_t dirChanged; };

// Called by the step interrupt on every tick. Integer-only: the ESP32 does not
// save FPU state for interrupts.
PC_INLINE PcTickOut pc_tick(PcStepper &st, PcRing &r) {
  PcTickOut o = {0, 0};
  if (st.segLeft == 0) {
    if (r.empty()) { st.busy = false; return o; }
    PC_BARRIER();
    const PcSegment &s = r.seg[r.tail % PC_RING];
    st.segLeft = s.steps;
    st.inc = s.inc;
    if (s.newBlock) {
      for (int i = 0; i < 3; i++) {
        st.abs[i] = s.abs[i];
        st.counter[i] = -(int32_t)(s.events >> 1);
      }
      st.events = s.events;
      if (s.dirNeg != st.dirNeg) o.dirChanged = 1;
      st.dirNeg = s.dirNeg;
    }
    PC_BARRIER();
    r.tail = r.tail + 1;
    st.busy = true;
    if (o.dirChanged) return o;   // step on the next tick, after DIR settles
  }
  st.phase += st.inc;
  if (st.phase < 65536u) return o;
  st.phase -= 65536u;
  for (int i = 0; i < 3; i++) {
    st.counter[i] += (int32_t)st.abs[i];
    if (st.counter[i] > 0) {
      st.counter[i] -= (int32_t)st.events;
      o.stepMask |= (uint8_t)(1u << i);
      st.pos[i] = st.pos[i] + (((st.dirNeg >> i) & 1) ? -1 : 1);
    }
  }
  st.segLeft--;
  return o;
}

// ============================================================== planner
struct PcBlock {
  int32_t  d[3];          // signed motor steps
  uint32_t events;        // max |d|
  float len;              // mm (Cartesian)
  float vNom;             // mm/s
  float acc;              // mm/s^2
  float vEntry, vMaxEntry;
  bool  locked;           // entry speed is committed (block is executing / next)
};

struct PcMotionCfg {
  float tickHz = 25000.0f;     // step interrupt rate
  float sliceS = 0.0025f;      // segment length in time
  float junctionDev = 0.02f;   // mm, how far a corner may be "rounded" (grbl's definition)
};

// The look-ahead planner and segment generator. Lives in the motion task.
//
// Planning is grbl's scheme: every queued block may be entered at most at its
// junction speed, the last queued block must be able to stop, and a backward
// then forward pass over the queue turns that into the fastest feasible entry
// speeds. Once the generator starts a block, that block's entry speed and its
// successor's are LOCKED, so later blocks can only ever raise the plan, never
// invalidate what the motors are already doing.
static const int PC_PLAN = 32;
struct PcPlanner {
  PcBlock b[PC_PLAN];
  int head = 0, count = 0;
  int32_t posX = 0, posY = 0;          // Cartesian position of the queue end, in steps
  float pux = 0, puy = 0, pvNom = 0;   // direction + speed of the last queued block

  // generator state (block at head)
  bool  gen = false, exitZeroCommitted = false;
  float t1 = 0, t2 = 0, t3 = 0, sa = 0, sc = 0, vp = 0, v0 = 0, v1 = 0, a = 0;
  float t = 0, ticksCarry = 0;
  uint32_t done = 0;
  bool firstSeg = false;

  PcBlock &at(int i) { return b[(head + i) % PC_PLAN]; }
  bool full() const { return count >= PC_PLAN; }
  bool empty() const { return count == 0; }

  void reset(int32_t x, int32_t y) {
    head = count = 0; gen = false; exitZeroCommitted = false;
    posX = x; posY = y; pvNom = 0;
  }

  // Queue a straight move to Cartesian (tx, ty) in steps. Returns false only
  // when the queue is full (try again after generate()).
  bool add(const PlotterCfg &c, const PcMotionCfg &m, int32_t tx, int32_t ty,
           float vNom, float acc) {
    long dx = tx - posX, dy = ty - posY;
    if (dx == 0 && dy == 0) return true;
    if (full()) return false;
    long da, db;
    pc_motorDeltas(c, dx, dy, da, db);
    long dc = (c.motor3 == PC_MOTOR3_COPY_Y && !c.coreXY) ? db : 0;
    float ex = (float)dx / c.stepsPerMmX, ey = (float)dy / c.stepsPerMmY;
    float len = sqrtf(ex * ex + ey * ey);
    uint32_t ev = (uint32_t)labs(da);
    if ((uint32_t)labs(db) > ev) ev = (uint32_t)labs(db);
    if ((uint32_t)labs(dc) > ev) ev = (uint32_t)labs(dc);

    PcBlock &B = b[(head + count) % PC_PLAN];
    B.d[0] = (int32_t)da; B.d[1] = (int32_t)db; B.d[2] = (int32_t)dc;
    B.events = ev;
    B.len = len;
    B.acc = acc;
    // The interrupt emits at most one event per tick; stay 10% under that.
    float vCap = 0.9f * m.tickHz * len / (float)ev;
    B.vNom = vNom < vCap ? vNom : vCap;
    float ux = ex / len, uy = ey / len;

    float vMax = 0;
    if (count > 0 && !(count == 1 && gen && exitZeroCommitted)) {
      float cosT = -(pux * ux + puy * uy);   // 1 = full reversal, -1 = straight on
      float vj;
      if (cosT < -0.9999f) vj = 1e9f;
      else if (cosT > 0.9999f) vj = 0.0f;
      else {
        float sh = sqrtf(0.5f * (1.0f - cosT));   // sin(theta/2)
        vj = sqrtf(acc * m.junctionDev * sh / (1.0f - sh));
      }
      vMax = vj;
      if (B.vNom < vMax) vMax = B.vNom;
      if (pvNom < vMax) vMax = pvNom;
    }
    B.vMaxEntry = vMax;
    B.vEntry = vMax;
    B.locked = (count == 1 && gen && exitZeroCommitted);   // predecessor already stopping
    if (B.locked) B.vEntry = B.vMaxEntry = 0;
    count++;
    posX = tx; posY = ty;
    pux = ux; puy = uy; pvNom = B.vNom;
    recalc();
    return true;
  }

  void recalc() {
    float next = 0;                       // the queue's last block must be able to stop
    for (int i = count - 1; i >= 0; i--) {
      PcBlock &B = at(i);
      if (B.locked) break;
      float v = sqrtf(next * next + 2.0f * B.acc * B.len);
      B.vEntry = B.vMaxEntry < v ? B.vMaxEntry : v;
      next = B.vEntry;
    }
    for (int i = 0; i + 1 < count; i++) {
      PcBlock &B = at(i), &C = at(i + 1);
      if (C.locked) continue;
      float v = sqrtf(B.vEntry * B.vEntry + 2.0f * B.acc * B.len);
      if (C.vEntry > v) C.vEntry = v;
    }
  }

  // Distance along the head block at time tt (trapezoid / triangle profile).
  float sAt(float tt) const {
    if (tt <= t1) return v0 * tt + 0.5f * a * tt * tt;
    if (tt <= t2) return sa + vp * (tt - t1);
    if (tt <= t3) { float u = tt - t2; return sa + sc + vp * u - 0.5f * a * u * u; }
    return 1e30f;
  }

  void startHead() {
    PcBlock &B = at(0);
    B.locked = true;
    v0 = B.vEntry;
    if (count > 1) { v1 = at(1).vEntry; at(1).locked = true; exitZeroCommitted = false; }
    else           { v1 = 0;            exitZeroCommitted = true; }
    a = B.acc;
    float L = B.len;
    float vp2 = 0.5f * (2.0f * a * L + v0 * v0 + v1 * v1);
    if (B.vNom * B.vNom < vp2) vp2 = B.vNom * B.vNom;
    vp = sqrtf(vp2);
    if (vp < v0) vp = v0;
    if (vp < v1) vp = v1;
    sa = (vp * vp - v0 * v0) / (2.0f * a);
    float sd = (vp * vp - v1 * v1) / (2.0f * a);
    sc = L - sa - sd; if (sc < 0) sc = 0;
    t1 = (vp - v0) / a;
    t2 = t1 + (vp > 0 ? sc / vp : 0);
    t3 = t2 + (vp - v1) / a;
    t = 0; done = 0; gen = true; firstSeg = true;
  }

  // Cut planned blocks into segments until the ring is full or the queue is
  // empty. Returns the number of segments produced.
  int generate(PcRing &r, const PcMotionCfg &m) {
    int made = 0;
    while (!r.full()) {
      if (!gen) {
        if (count == 0) return made;
        startHead();
      }
      PcBlock &B = at(0);
      // The block's last slice ends exactly when the block does, so a block
      // that finishes mid-slice does not smear its final steps over the rest
      // of the slice (measured: +13% on 1 mm collinear blocks without this).
      float rem = t3 - t;
      bool last = rem <= m.sliceS;
      float dt = last ? (rem > 0 ? rem : 0) : m.sliceS;
      t += dt;
      ticksCarry += dt * m.tickHz;
      uint32_t target;
      if (last) target = B.events;
      else {
        float s = sAt(t);
        float f = s / B.len;
        target = f >= 1.0f ? B.events : (uint32_t)(f * (float)B.events);
        if (target > B.events) target = B.events;
      }
      uint32_t steps = target - done;
      if (steps == 0) continue;
      uint32_t ticks = (uint32_t)(ticksCarry + 0.5f);
      if (ticks < 1) ticks = 1;
      uint64_t inc = (((uint64_t)steps << 16) + ticks - 1) / ticks;
      if (inc > 65536) inc = 65536;
      if (inc < 1) inc = 1;
      PcSegment &S = r.slot();
      S.steps = steps;
      S.inc = (uint32_t)inc;
      S.newBlock = firstSeg ? 1 : 0;
      if (firstSeg) {
        S.dirNeg = 0;
        for (int i = 0; i < 3; i++) {
          S.abs[i] = (uint32_t)labs(B.d[i]);
          if (B.d[i] < 0) S.dirNeg |= (uint8_t)(1u << i);
        }
        S.events = B.events;
        firstSeg = false;
      }
      r.push();
      made++;
      ticksCarry -= (float)ticks;      // keep the fraction: 62.5-tick slices must not round to 63
      if (ticksCarry < -1.0f) ticksCarry = -1.0f;
      done = target;
      if (done >= B.events) {          // block finished
        head = (head + 1) % PC_PLAN;
        count--;
        gen = false;
        ticksCarry = 0;
        if (count == 0) exitZeroCommitted = false;
      }
    }
    return made;
  }
};

// ============================================================== TMC2209 UART
// Datasheet section 4: sync nibble 0x05, slave address 0..3 (MS1 = bit 0,
// MS2 = bit 1), register with bit 7 set for a write, 32-bit data high byte
// first, CRC8 (polynomial x^8+x^2+x+1, LSB first, initial 0) over all bytes.
enum : uint8_t {
  TMC_GCONF = 0x00, TMC_GSTAT = 0x01, TMC_IFCNT = 0x02, TMC_IOIN = 0x06,
  TMC_IHOLD_IRUN = 0x10, TMC_TPOWERDOWN = 0x11, TMC_TPWMTHRS = 0x13,
  TMC_TCOOLTHRS = 0x14, TMC_SGTHRS = 0x40, TMC_SG_RESULT = 0x41,
  TMC_CHOPCONF = 0x6C, TMC_DRV_STATUS = 0x6F,
};

// The datasheet's swuart_calcCRC() (section 4.2), byte for byte.
inline uint8_t pc_tmcCrc(const uint8_t *d, int len) {
  uint8_t crc = 0;
  for (int i = 0; i < len; i++) {
    uint8_t cur = d[i];
    for (int j = 0; j < 8; j++) {
      if ((crc >> 7) ^ (cur & 0x01)) crc = (uint8_t)((crc << 1) ^ 0x07);
      else                           crc = (uint8_t)(crc << 1);
      cur >>= 1;
    }
  }
  return crc;
}

inline void pc_tmcWriteFrame(uint8_t out[8], uint8_t addr, uint8_t reg, uint32_t v) {
  out[0] = 0x05; out[1] = addr; out[2] = (uint8_t)(reg | 0x80);
  out[3] = (uint8_t)(v >> 24); out[4] = (uint8_t)(v >> 16);
  out[5] = (uint8_t)(v >> 8);  out[6] = (uint8_t)v;
  out[7] = pc_tmcCrc(out, 7);
}

inline void pc_tmcReadRequest(uint8_t out[4], uint8_t addr, uint8_t reg) {
  out[0] = 0x05; out[1] = addr; out[2] = (uint8_t)(reg & 0x7F);
  out[3] = pc_tmcCrc(out, 3);
}

// Reply: 0x05, 0xFF (master address), register, data[3..0], CRC.
inline bool pc_tmcParseReply(const uint8_t in[8], uint8_t reg, uint32_t &v) {
  if ((in[0] & 0x0F) != 0x05 || in[1] != 0xFF || in[2] != (reg & 0x7F)) return false;
  if (pc_tmcCrc(in, 7) != in[7]) return false;
  v = ((uint32_t)in[3] << 24) | ((uint32_t)in[4] << 16) | ((uint32_t)in[5] << 8) | in[6];
  return true;
}

// Datasheet section 9: I_rms = (CS+1)/32 * Vfs/(Rsense + 0.02 ohm) / sqrt(2),
// Vfs = 0.325 V (vsense=0) or 0.180 V (vsense=1). Picks vsense=1 when the
// current is low enough, which keeps CS in the upper half of its range where
// the datasheet says microstepping is best ("IRUN is 16 to 31").
inline uint8_t pc_tmcCurrentScale(float irms, float rsense, bool &vsense) {
  const float k = 32.0f * 1.41421356f * (rsense + 0.02f);
  float cs = k * irms / 0.325f - 1.0f;
  vsense = false;
  if (cs < 16.0f) {
    float cs1 = k * irms / 0.180f - 1.0f;
    if (cs1 <= 31.0f) { cs = cs1; vsense = true; }
  }
  long r = lroundf(cs);
  return (uint8_t)(r < 0 ? 0 : (r > 31 ? 31 : r));
}
inline float pc_tmcCurrentFromScale(uint8_t cs, float rsense, bool vsense) {
  return (cs + 1) / 32.0f * (vsense ? 0.180f : 0.325f) / (rsense + 0.02f) / 1.41421356f;
}

// CHOPCONF.MRES: %0000 = 256 microsteps ... %1000 = full step.
inline uint8_t pc_tmcMres(uint16_t microsteps) {
  uint8_t m = 0;
  for (uint16_t u = 256; u > microsteps && m < 8; u >>= 1) m++;
  return m;
}

// ============================================================== marked paper
// The user jogs the pen to the sheet's four corners. The sheet is then a rigid
// copy of a W x H rectangle: rotated and moved, never sheared or stretched, so
// a tilted sheet gets text that is tilted with it, letters and all.
//
// Fit: W and H are the mean opposite-side lengths; the rotation and offset are
// the least-squares (Kabsch/Procrustes) fit of the ideal rectangle onto the
// four marks. rms is how far the marks are from that rectangle -- a mis-marked
// corner or a non-rectangular sheet shows up there, not as distorted writing.
struct PcPaper {
  bool  ok = false;
  float W = 0, H = 0;      // mm
  float c = 1, s = 0;      // cos/sin of the tilt
  float tx = 0, ty = 0;    // machine position of the sheet's bottom-left corner
  float rms = 0;           // mm
};

// Corners in machine mm, order: 0 bottom-left, 1 bottom-right, 2 top-right, 3 top-left.
inline PcPaper pc_fitPaper(const float x[4], const float y[4]) {
  PcPaper p;
  float W = 0.5f * (hypotf(x[1] - x[0], y[1] - y[0]) + hypotf(x[2] - x[3], y[2] - y[3]));
  float H = 0.5f * (hypotf(x[3] - x[0], y[3] - y[0]) + hypotf(x[2] - x[1], y[2] - y[1]));
  const float qx[4] = {0, W, W, 0}, qy[4] = {0, 0, H, H};
  float cqx = 0.5f * W, cqy = 0.5f * H, cmx = 0, cmy = 0;
  for (int i = 0; i < 4; i++) { cmx += x[i] / 4; cmy += y[i] / 4; }
  float sxx = 0, sxy = 0;
  for (int i = 0; i < 4; i++) {
    float ax = qx[i] - cqx, ay = qy[i] - cqy, bx = x[i] - cmx, by = y[i] - cmy;
    sxx += ax * bx + ay * by;        // cos part
    sxy += ax * by - ay * bx;        // sin part
  }
  float th = atan2f(sxy, sxx);
  p.c = cosf(th); p.s = sinf(th);
  p.tx = cmx - (p.c * cqx - p.s * cqy);
  p.ty = cmy - (p.s * cqx + p.c * cqy);
  float e = 0;
  for (int i = 0; i < 4; i++) {
    float mx = p.tx + p.c * qx[i] - p.s * qy[i], my = p.ty + p.s * qx[i] + p.c * qy[i];
    e += (mx - x[i]) * (mx - x[i]) + (my - y[i]) * (my - y[i]);
  }
  p.W = W; p.H = H; p.rms = sqrtf(e / 4);
  p.ok = W > 10 && H > 10;
  return p;
}

// A point in sheet coordinates (mm from its bottom-left corner, along its edges)
// -> machine coordinates.
inline void pc_paperToMachine(const PcPaper &p, float px, float py, float &mx, float &my) {
  mx = p.tx + p.c * px - p.s * py;
  my = p.ty + p.s * px + p.c * py;
}
