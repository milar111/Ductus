"""mine -- copy your own handwriting with one command.

    ./ductus mine

1. A recorder opens and gives you sentences to copy (made for a drawing tablet).
2. When you close it, the base model is fine-tuned on what you wrote.
3. You type text and see it written in your hand.

Everything is kept in ./my_hand/. Run it again to add more ink, retrain, or
just write. Training takes hours: leave the computer on and plugged in.
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAUNCHER = os.path.join(ROOT, "ductus")
HOME = "my_hand"
INK = os.path.join(HOME, "ink.json")
MODEL = os.path.join(HOME, "model.pth")
LAST = os.path.join(HOME, "last.txt")
MIN_LINES = 50          # smallest amount of ink anyone has trained on here


def run(*args):
    return subprocess.call([sys.executable, LAUNCHER, *args])


def ask(question, default=False):
    tail = " [Y/n] " if default else " [y/N] "
    try:
        a = input(question + tail).strip().lower()
    except EOFError:
        return default
    return default if not a else a.startswith("y")


def lines_recorded():
    try:
        return len(json.load(open(INK)))
    except (OSError, ValueError):
        return 0


def collect():
    print("\n== 1/3  Recording ==\nCopy each sentence, press Enter (Save & Next), and close the window when you stop.\n"
          "More lines is better. Your place is remembered.")
    run("collect", "--out", INK)
    n = lines_recorded()
    print(f"{n} lines recorded.")
    return n


def train(epochs):
    print(f"\n== 2/3  Training ==\nFine-tuning on {lines_recorded()} lines, {epochs} epochs. This takes hours.")
    code = run("train", "--fine-tune", "pretrained_model.pth", "--dataset", INK,
               "--max-seq-len", "2600", "--rehearse", "0", "--eos-weight", "8",
               "--ctc-loss", "3.0", "--dequantize", "1.0", "--epochs", str(epochs),
               "--out", MODEL)
    return code == 0 and os.path.exists(MODEL)


def write_loop():
    print("\n== 3/3  Write ==\nType a sentence and it is written in your hand. Empty line to quit.")
    while True:
        try:
            text = input("\n> ").strip()
        except EOFError:
            break
        if not text:
            break
        if run("export", text, "--model", MODEL, "--end", "lift", "--bias", "1.3", "--out", LAST) != 0:
            print("Could not write that, try other words.")
            continue
        print(f"Saved {LAST}. To plot it: ./ductus plot vbsm.local --file {LAST} --start")
        if os.environ.get("DUCTUS_NO_WINDOW") != "1":
            run("view", "--from-file", LAST)


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--epochs", type=int, default=120, help="training epochs (default 120)")
    a = ap.parse_args()
    os.makedirs(HOME, exist_ok=True)

    have_model = os.path.exists(MODEL)
    if have_model and not ask("You already trained a model. Record more and retrain?"):
        return write_loop()

    n = lines_recorded()
    if n and not ask(f"{n} lines already recorded. Record more?", default=n < MIN_LINES):
        pass
    else:
        n = collect()
    if n == 0:
        sys.exit("Nothing recorded, so nothing to learn from. Run ./ductus mine again.")
    if n < MIN_LINES and not ask(f"Only {n} lines. Under {MIN_LINES} rarely looks like you. Train anyway?"):
        sys.exit("Run ./ductus mine again to keep recording.")

    if not train(a.epochs):
        sys.exit("Training did not finish. Run ./ductus mine again.")
    write_loop()


if __name__ == "__main__":
    main()
