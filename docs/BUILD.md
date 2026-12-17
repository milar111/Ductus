# Build guide

From an empty bench to handwriting on paper. Seven steps.

---

## 1. Parts

| Part | Notes |
|------|-------|
| The board | order it from the files in [`hardware/pcb/production/`](../hardware/pcb/production/) |
| ESP32-WROOM-32E-**N8** | not the -R2 variant |
| 3x TMC2209 drivers | StepStick format, MKS V2.0 |
| NEMA17 steppers, 1.8° | 17HS8401 |
| Hobby servo | the pen lift |
| 12 V 3 A supply | motors |
| Printed parts | 10 STL files in [`hardware/stl/`](../hardware/stl/) |
| 8 mm linear shafts | 2x 500 mm (X), 2x 400 mm (Y) |
| Bearings | 8x LM8UU, 10x F623ZZ flange |
| Belt and pulleys | GT2 6 mm belt (~2.1 m), 2x GT2 20T, 5 mm bore |
| Bolts | 4x M3 x 25 mm + nuts (carriage) |

<div align="center">
<img src="img/exploded.jpg" alt="Exploded view" width="100%">
</div>

## 2. The board

<div align="center">
<img src="img/pcb-top.png" alt="Board, top" width="48%">
<img src="img/pcb-bottom.png" alt="Board, bottom" width="48%">
</div>

Upload `VBSM_pcb.kicad_pcb_gerber.zip` to a fab house, with `..._bom.csv` and `..._positions.csv` if you want it assembled. The editable KiCad files are `VBSM_pcb.kicad_sch` and `VBSM_pcb.kicad_pcb` next to the `production/` folder.

<details>
<summary>Full schematic</summary>
<img src="img/schematic.png" alt="Schematic">
</details>

## 3. Flash the firmware

Over USB, once. No libraries needed.

```bash
arduino-cli core install esp32:esp32
arduino-cli compile --fqbn esp32:esp32:esp32:FlashSize=8M firmware/vbsm_plotter
arduino-cli upload  --fqbn esp32:esp32:esp32:FlashSize=8M -p /dev/cu.usbserial-XXXX firmware/vbsm_plotter
```

The board has 8 MB of flash. `firmware/vbsm_plotter/partitions.csv` splits it into two app slots and a 4 MB file system for saved jobs (the **Shots** list on the page). Saved jobs live in `/lib` on the plotter, as `.txt` or gzipped `.txt.gz`. Add one from the page (File tab, "also save it in Shots"), or build a whole file system image and flash it:

```bash
mkdir -p fs/lib && gzip -9nc job.txt > fs/lib/My_job.txt.gz
mklittlefs -c fs -b 4096 -p 256 -s 0x420000 fs.bin
esptool --port /dev/cu.usbserial-XXXX write-flash 0x3D0000 fs.bin
```

Later updates can go over WiFi from the plotter's page: Diagnostics, Update firmware.

## 4. Before the first power-up (12 V unplugged)

- Drivers seated the right way round: the **EN pin** of each goes to the socket pin marked EN.
- Find each motor's coil pairs with a multimeter (about 1.5 Ω inside a pair): pair A to 1A/1B, pair B to 2A/2B.
- Servo on the servo header (signal, +5 V, GND). Limit switches, if any, between signal and GND.
- Never plug or unplug a motor with 12 V on.

## 5. Connect

<div align="center">
<img src="img/ui.jpg" alt="The plotter's web page" width="640">
</div>

1. Join the plotter's WiFi, **vbsm-plotter** (password `plotter123`), and open http://192.168.4.1.
2. In the **WiFi** card enter your own network and save. It reboots onto it and is then at **http://vbsm.local**.
3. Switch on 12 V. The header should show `drv X: ok` and `drv Y: ok`.
4. Jog X+ and Y+. If a direction is wrong, flip it in Settings (Invert X / Invert Y).

Lost? The USB serial monitor (115200 baud) prints the address, and `help` lists recovery commands.

## 6. Calibrate (once)

1. **Pen height**: Control, Calibrate Z. Nudge until the pen just touches, **Set DOWN here**. Nudge until it is 2 to 3 mm clear, **Set UP here**.
2. **Distance**: Job, Test pattern, plot it, measure the 100 mm square. In Settings set travel per motor turn = old value x measured / 100.
3. **Home**: set up homing in Settings (switches, or StallGuard), then press **Home**.
4. **Paper area**: jog to the lowest-left reachable point and press *Mark bottom-left*, then to the highest-right and press *Mark top-right*.

## 7. Write

```bash
./ductus export "Hello Ductus" --bias 1.3
./ductus plot vbsm.local --start --watch
```

Or upload `machine_instructions.txt` on the page's **File / SVG** tab. Pause lifts the pen, Stop finishes the current stroke and lifts.

If something goes wrong, the **Diagnostics** card has the event log, the last reset reason and a *Download report* button. A job that stopped half way can be resumed with **Start from point**.

---

Optional: the motion code has a host-side test, `cd firmware/test && c++ -std=c++17 -O2 -o test_motion test_motion.cpp && ./test_motion`.
