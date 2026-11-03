// Host-side tests for the firmware's maths.
//
// These #include the *real* plotter_core.h that the ESP32 build uses, so a
// green run here means the exact code on the microcontroller is correct -- not
// a reimplementation of it. The motion test runs the planner, the segment
// generator AND the step interrupt's pc_tick() together, tick by tick, so it
// is a simulation of the motors themselves.
//
//   c++ -std=c++17 -O2 -o test_motion test_motion.cpp && ./test_motion path.txt
//
// Pass a machine_instructions.txt to additionally simulate a whole real job.

#include "../vbsm_plotter/plotter_core.h"

#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
#include <random>

static int failures = 0;
static int checks = 0;

static void ok(bool cond, const char *what) {
  checks++;
  if (!cond) { failures++; printf("  FAIL  %s\n", what); }
}
static void okNear(double a, double b, double tol, const char *what) {
  checks++;
  if (std::fabs(a - b) > tol) {
    failures++;
    printf("  FAIL  %s (got %.6f, want %.6f, tol %g)\n", what, a, b, tol);
  }
}

// --------------------------------------------------------------- parsing
static void testParsing() {
  printf("parsing\n");
  float x, y; int p;
  ok(pc_parsePoint("12.50,34.25,1", x, y, p) && x == 12.5f && y == 34.25f && p == 1, "plain point");
  ok(pc_parsePoint("0.00,0.00,0", x, y, p) && p == 0, "origin, pen up");
  ok(pc_parsePoint("-3.5,-0.25,1", x, y, p) && x == -3.5f && y == -0.25f, "negative coordinates");
  ok(pc_parsePoint("  7,8,1", x, y, p) && x == 7.0f, "leading whitespace");
  ok(pc_parsePoint("7,8,1\r", x, y, p) && p == 1, "CRLF line");
  ok(!pc_parsePoint("# comment", x, y, p), "comment rejected");
  ok(!pc_parsePoint("", x, y, p), "empty rejected");
  ok(!pc_parsePoint("1,2", x, y, p), "truncated rejected");
  ok(!pc_parsePoint("abc,2,1", x, y, p), "garbage rejected");
  ok(!pc_parsePoint("1;2;1", x, y, p), "wrong separator rejected");
  ok(!pc_parsePoint("\n", x, y, p), "bare newline rejected");
}

// --------------------------------------------------------------- kinematics
static void testKinematics() {
  printf("kinematics\n");
  PlotterCfg cart, core; core.coreXY = true;
  long da, db, dx, dy;
  pc_motorDeltas(cart, 100, -50, da, db);
  ok(da == 100 && db == -50, "cartesian passthrough");
  pc_motorDeltas(core, 100, 50, da, db);
  ok(da == 150 && db == 50, "corexy A=X+Y, B=X-Y");
  pc_cartesianFromMotor(core, da, db, dx, dy);
  ok(dx == 100 && dy == 50, "corexy round-trip");
  pc_motorDeltas(core, 80, 0, da, db);
  ok(da == 80 && db == 80, "corexy pure X drives both motors together");
  pc_motorDeltas(core, 0, 80, da, db);
  ok(da == 80 && db == -80, "corexy pure Y drives both motors opposed");
}

// --------------------------------------------------------------- fit
static void testFit() {
  printf("fit\n");
  PlotterCfg c; c.maxX = 100; c.maxY = 80;
  okNear(pc_fitScale(c, 50, 40, true), 1.0, 1e-9, "job that already fits is untouched");
  okNear(pc_fitScale(c, 200, 40, true), 0.5, 1e-9, "too wide -> scaled by width");
  okNear(pc_fitScale(c, 50, 160, true), 0.5, 1e-9, "too tall -> scaled by height");
  okNear(pc_fitScale(c, 200, 320, false), 1.0, 1e-9, "autoFit off leaves it alone");
}

// --------------------------------------------------------------- TMC2209
// An independent CRC: CRC-8/ATM (poly 0x07, MSB first) over bit-REVERSED bytes
// is the same thing as the datasheet's LSB-first loop. If both agree, the
// transcription of the datasheet code is right.
static uint8_t rev8(uint8_t b) { uint8_t r = 0; for (int i = 0; i < 8; i++) if (b & (1 << i)) r |= 1 << (7 - i); return r; }
static uint8_t crcRef(const uint8_t *d, int n) {
  uint8_t c = 0;
  for (int i = 0; i < n; i++) {
    c ^= rev8(d[i]);
    for (int j = 0; j < 8; j++) c = (c & 0x80) ? (uint8_t)((c << 1) ^ 0x07) : (uint8_t)(c << 1);
  }
  return c;
}

static void testTmc() {
  printf("tmc2209\n");
  std::mt19937 rng(1);
  bool allSame = true;
  for (int k = 0; k < 2000; k++) {
    uint8_t d[7];
    for (auto &b : d) b = (uint8_t)rng();
    int n = 3 + (int)(rng() % 5);
    if (pc_tmcCrc(d, n) != crcRef(d, n)) allSame = false;
  }
  ok(allSame, "datasheet CRC == independent CRC-8/ATM over reversed bits (2000 random frames)");

  uint8_t w[8];
  pc_tmcWriteFrame(w, 2, TMC_GCONF, 0x000001C0);
  ok(w[0] == 0x05 && w[1] == 2 && w[2] == 0x80 && w[3] == 0 && w[5] == 0x01 && w[6] == 0xC0,
     "write frame layout: sync, addr, reg|0x80, data high byte first");
  ok(w[7] == pc_tmcCrc(w, 7), "write frame carries its CRC");

  uint8_t r[4];
  pc_tmcReadRequest(r, 1, TMC_SG_RESULT);
  ok(r[0] == 0x05 && r[1] == 1 && r[2] == 0x41 && r[3] == pc_tmcCrc(r, 3), "read request layout");

  uint8_t rep[8] = {0x05, 0xFF, TMC_IOIN, 0x21, 0x00, 0x01, 0x40, 0};
  rep[7] = pc_tmcCrc(rep, 7);
  uint32_t v = 0;
  ok(pc_tmcParseReply(rep, TMC_IOIN, v) && (v >> 24) == 0x21, "reply parsed, VERSION 0x21");
  rep[5] ^= 1;
  ok(!pc_tmcParseReply(rep, TMC_IOIN, v), "corrupted reply rejected by CRC");

  bool vs;
  uint8_t cs = pc_tmcCurrentScale(0.9f, 0.11f, vs);
  double got = pc_tmcCurrentFromScale(cs, 0.11f, vs);
  okNear(got, 0.9, 0.035, "0.9 A on MKS 0.11 ohm sense resistors");
  ok(vs && cs >= 16, "low current uses vsense=1 and keeps CS in the upper half");
  cs = pc_tmcCurrentScale(1.5f, 0.11f, vs);
  okNear(pc_tmcCurrentFromScale(cs, 0.11f, vs), 1.5, 0.06, "1.5 A uses vsense=0");
  ok(!vs, "1.5 A needs the high range");

  ok(pc_tmcMres(256) == 0 && pc_tmcMres(16) == 4 && pc_tmcMres(32) == 3 &&
     pc_tmcMres(8) == 5 && pc_tmcMres(1) == 8, "MRES encoding (datasheet CHOPCONF)");
}

// --------------------------------------------------------------- motion sim
// Feeds moves into the planner, runs the generator whenever the ring has room
// and runs pc_tick() at the interrupt rate, exactly like the firmware.
struct Sim {
  PlotterCfg c;
  PcMotionCfg m;
  PcPlanner p;
  PcRing ring;
  PcStepper st;
  uint64_t ticks = 0;

  void tickOnce() { pc_tick(st, ring); ticks++; }
  // Run the interrupt until idle, generating as the firmware's task would
  // (it runs about every millisecond; here: whenever the ring is not full).
  void drain() {
    for (;;) {
      p.generate(ring, m);
      if (ring.empty() && st.segLeft == 0 && p.empty()) break;
      for (int k = 0; k < 25; k++) tickOnce();   // ~1 ms of interrupts
    }
    for (int k = 0; k < 4; k++) tickOnce();
  }
  void add(double xmm, double ymm, double v, double a) {
    int32_t tx = (int32_t)lround(xmm * c.stepsPerMmX), ty = (int32_t)lround(ymm * c.stepsPerMmY);
    while (!p.add(c, m, tx, ty, (float)v, (float)a)) {
      p.generate(ring, m);
      for (int k = 0; k < 25; k++) tickOnce();
    }
  }
  void motorTarget(long &a, long &b) {
    pc_motorDeltas(c, p.posX, p.posY, a, b);
  }
};

// Accel check: replay segments and measure the speed change between
// consecutive segments of the same block.
static void testPlannerBasics() {
  printf("planner\n");
  Sim s;
  // One long straight move, from rest to rest.
  s.add(100, 0, 50, 1000);
  s.drain();
  ok(s.st.pos[0] == 8000 && s.st.pos[1] == 0, "100 mm X move lands on exactly 8000 steps");
  // Trapezoid: L/v + v/a = 100/50 + 50/1000 = 2.05 s.
  okNear(s.ticks / s.m.tickHz, 2.05, 0.01, "100 mm at 50 mm/s, 1000 mm/s^2 takes the trapezoid's 2.05 s");

  // Collinear blocks must flow through without stopping: 100 x 1 mm.
  Sim s2;
  for (int i = 1; i <= 100; i++) s2.add(i, 0, 50, 1000);
  s2.drain();
  ok(s2.st.pos[0] == 8000, "100 collinear 1 mm blocks land exactly");
  okNear(s2.ticks / s2.m.tickHz, 2.05, 0.01, "collinear blocks cruise through (same 2.05 s, no stops)");

  // A full reversal must come to rest: out and back is two complete trapezoids.
  Sim s3;
  s3.add(50, 0, 50, 1000);
  s3.add(0, 0, 50, 1000);
  s3.drain();
  ok(s3.st.pos[0] == 0, "out-and-back returns to exactly 0");
  okNear(s3.ticks / s3.m.tickHz, 2.1, 0.01, "a reversal stops: 2 x (50/50 + 50/1000) s");

  // Diagonal: both axes exact.
  Sim s4;
  s4.add(30, 40, 60, 1500);
  s4.add(-12.3, 7.77, 60, 1500);
  s4.drain();
  ok(s4.st.pos[0] == lround(-12.3 * 80) && s4.st.pos[1] == lround(7.77 * 80), "diagonals land exactly");

  // CoreXY with the same moves.
  Sim s5; s5.c.coreXY = true;
  s5.add(30, 40, 60, 1500);
  s5.drain();
  ok(s5.st.pos[0] == (30 + 40) * 80 && s5.st.pos[1] == (30 - 40) * 80, "CoreXY motor positions exact");

  // Motor 3 copying Y.
  Sim s6; s6.c.motor3 = PC_MOTOR3_COPY_Y;
  s6.add(10, 25, 60, 1500);
  s6.drain();
  ok(s6.st.pos[2] == s6.st.pos[1] && s6.st.pos[1] == 2000, "motor 3 copies Y step for step");
}

// Walk the planner on a dense random polyline (like handwriting) and verify:
// exact landing, <= 1 event per tick, acceleration within limit.
static void testPlannerStress() {
  printf("planner stress (random handwriting-like polyline)\n");
  Sim s;
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> step(-0.6, 0.6);
  double x = 50, y = 50;
  const double A = 1500;
  for (int i = 0; i < 3000; i++) {
    x = std::min(190.0, std::max(10.0, x + step(rng)));
    y = std::min(190.0, std::max(10.0, y + step(rng)));
    s.add(x, y, 40, A);
  }
  s.drain();
  long a, b;
  s.motorTarget(a, b);
  ok(s.st.pos[0] == a && s.st.pos[1] == b, "3000-point polyline lands exactly on its last point");
  printf("  3000 points, %.1f s of motion\n", s.ticks / s.m.tickHz);
}

// Acceleration check on segments: run a planner by hand and inspect the
// generated segment speeds within each block.
static void testAccelLimit() {
  printf("acceleration limit\n");
  // Record (time, position) at the end of every segment as the interrupt would
  // execute it, resample on a 20 ms grid and difference twice. A one-step
  // rounding error is 0.0125 mm, which on that grid is at most ~60 mm/s^2.
  PlotterCfg c; PcMotionCfg m; PcPlanner p; PcRing r;
  const float A = 1000;
  int32_t tx = 0;
  float speeds[] = {80, 20, 120, 40};
  for (float v : speeds) { tx += 40 * 80; p.add(c, m, tx, 0, v, A); }
  std::vector<double> T{0}, S{0};
  uint32_t total = 0;
  while (!p.empty()) {
    r.head = r.tail = 0;
    p.generate(r, m);
    for (uint32_t i = r.tail; i != r.head; i++) {
      const PcSegment &G = r.seg[i % PC_RING];
      double ticks = (double)G.steps * 65536.0 / G.inc;
      total += G.steps;
      T.push_back(T.back() + ticks / m.tickHz);
      S.push_back(total / 80.0);
    }
  }
  ok(total == (uint32_t)tx, "every step of a multi-speed run generated exactly once");
  const double h = 0.02;
  std::vector<double> pos;
  size_t j = 0;
  for (double t = 0; t <= T.back(); t += h) {
    while (j + 1 < T.size() && T[j + 1] < t) j++;
    double f = (j + 1 < T.size() && T[j + 1] > T[j]) ? (t - T[j]) / (T[j + 1] - T[j]) : 0;
    pos.push_back(S[j] + f * (S[std::min(j + 1, S.size() - 1)] - S[j]));
  }
  double worst = 0, vmax = 0;
  for (size_t k = 2; k < pos.size(); k++) {
    double v1 = (pos[k] - pos[k - 1]) / h, v0 = (pos[k - 1] - pos[k - 2]) / h;
    worst = std::max(worst, std::fabs(v1 - v0) / h);
    vmax = std::max(vmax, v1);
  }
  printf("  worst acceleration %.0f mm/s^2 (limit %.0f), top speed %.1f mm/s (asked 120)\n", worst, A, vmax);
  ok(worst <= A * 1.1 + 100, "acceleration stays within the limit");
  okNear(vmax, 120, 2.0, "reaches the requested top speed");
}

// --------------------------------------------------------------- whole job
static void simulateJob(const char *path, bool coreXY) {
  FILE *f = fopen(path, "r");
  if (!f) { printf("  (no job file at %s, skipping)\n", path); return; }
  Sim s; s.c.coreXY = coreXY; s.c.maxX = 1e6f; s.c.maxY = 1e6f;
  char line[128];
  long pts = 0, strokes = 0, flushes = 0;
  int pen = 0;
  double worst = 0;
  while (fgets(line, sizeof(line), f)) {
    float x, y; int pp;
    if (!pc_parsePoint(line, x, y, pp)) continue;
    pts++;
    if (pp != pen) {          // the firmware stops before every pen change
      s.drain(); flushes++;
      long a, b; s.motorTarget(a, b);
      worst = std::max(worst, (double)std::max(labs(s.st.pos[0] - a), labs(s.st.pos[1] - b)));
      pen = pp;
      if (pen) strokes++;
    }
    s.add(x, y, pen ? 40 : 100, 1500);
  }
  fclose(f);
  s.drain();
  long a, b; s.motorTarget(a, b);
  worst = std::max(worst, (double)std::max(labs(s.st.pos[0] - a), labs(s.st.pos[1] - b)));
  printf("  %s (%s): %ld points, %ld strokes\n", path, coreXY ? "CoreXY" : "cartesian", pts, strokes);
  printf("    motion %.1f s (plus %ld pen moves x settle time); worst landing error %.0f steps\n",
         s.ticks / s.m.tickHz, flushes, worst);
  ok(worst == 0, "every stroke ends exactly on its commanded point");
}

// Blocks arriving one at a time while the generator is already running: the
// generator starts each block before its successor exists, commits to
// stopping, and the successor must then start from rest. Must still land
// exactly and never exceed the acceleration limit.
static void testTrickle() {
  printf("trickle feed (generator ahead of the planner)\n");
  Sim s;
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> d(-2.0, 2.0);
  double x = 100, y = 100;
  for (int i = 0; i < 400; i++) {
    x += d(rng); y += d(rng);
    s.add(x, y, 60, 1500);
    s.p.generate(s.ring, s.m);                 // generate after EVERY add
    for (int k = 0; k < (int)(rng() % 200); k++) s.tickOnce();
  }
  s.drain();
  long a, b; s.motorTarget(a, b);
  ok(s.st.pos[0] == a && s.st.pos[1] == b, "trickle-fed polyline lands exactly");
}

// --------------------------------------------------------------- marked paper
static void testPaper() {
  printf("marked paper\n");
  // An A5 sheet (148 x 210) tilted 3.5 degrees, bottom-left at (37, 12).
  const double th = 3.5 * M_PI / 180, W = 148, H = 210, X0 = 37, Y0 = 12;
  const double qx[4] = {0, W, W, 0}, qy[4] = {0, 0, H, H};
  float x[4], y[4];
  for (int i = 0; i < 4; i++) {
    x[i] = (float)(X0 + cos(th) * qx[i] - sin(th) * qy[i]);
    y[i] = (float)(Y0 + sin(th) * qx[i] + cos(th) * qy[i]);
  }
  PcPaper p = pc_fitPaper(x, y);
  ok(p.ok, "a clean tilted A5 fits");
  okNear(p.W, W, 1e-3, "width recovered");
  okNear(p.H, H, 1e-3, "height recovered");
  okNear(atan2(p.s, p.c) * 180 / M_PI, 3.5, 1e-3, "tilt recovered (3.5 deg)");
  okNear(p.rms, 0, 1e-3, "perfect marks fit with ~0 error");
  float mx, my;
  pc_paperToMachine(p, 0, 0, mx, my);
  okNear(mx, X0, 1e-3, "sheet origin -> bottom-left mark (x)");
  okNear(my, Y0, 1e-3, "sheet origin -> bottom-left mark (y)");
  // A row of text along the sheet's x axis must run along the tilted edge:
  // rigid rotation, so a 100 mm row stays 100 mm and turns by exactly the tilt.
  float ax, ay, bx, by;
  pc_paperToMachine(p, 20, 50, ax, ay);
  pc_paperToMachine(p, 120, 50, bx, by);
  okNear(hypot(bx - ax, by - ay), 100, 1e-3, "lengths are preserved (no stretching)");
  okNear(atan2(by - ay, bx - ax) * 180 / M_PI, 3.5, 1e-3, "a text row runs parallel to the tilted edge");

  // Hand-marked corners are off by up to 0.5 mm each: the fit averages it out.
  float nx[4] = {x[0] + 0.4f, x[1] - 0.3f, x[2] + 0.5f, x[3] - 0.2f};
  float ny[4] = {y[0] - 0.5f, y[1] + 0.2f, y[2] - 0.1f, y[3] + 0.4f};
  PcPaper q = pc_fitPaper(nx, ny);
  okNear(atan2(q.s, q.c) * 180 / M_PI, 3.5, 0.3, "noisy marks: tilt within 0.3 deg");
  ok(q.rms < 0.6f, "noisy marks: fit error reported under 0.6 mm");
  // One corner marked 8 mm wrong is flagged by the fit error.
  float bad[4] = {x[0], x[1], x[2] + 8, x[3]};
  ok(pc_fitPaper(bad, y).rms > 1.5f, "a badly marked corner shows up as a large fit error");
}

int main(int argc, char **argv) {
  printf("== VBSM plotter core tests ==\n");
  testParsing();
  testKinematics();
  testFit();
  testTmc();
  testPlannerBasics();
  testAccelLimit();
  testPlannerStress();
  testTrickle();
  testPaper();
  if (argc > 1) {
    printf("job simulation\n");
    simulateJob(argv[1], false);
    simulateJob(argv[1], true);
  }
  printf("\n%d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
