"""
prompts.py
----------
Curated "mock data" prompts for collect_data.py so you never have to invent
sentences while recording your handwriting. The set is engineered for good
handwriting-synthesis coverage rather than random filler:

  * Pangrams first      -- every letter of the alphabet appears early, so even a
                           short session teaches the model every glyph.
  * Full character set  -- across the list you write all lower/upper letters,
                           digits 0-9, and the common punctuation the IAM
                           vocabulary actually contains
                           (. , ' " ! ? : ; - ( ) and space).
  * Natural phrasing    -- real words/sentences, varied length, so the model
                           learns realistic letter joins and spacing, not noise.
  * In-vocabulary only  -- no characters outside the pretrained IAM vocab, so no
                           sample gets silently dropped at fine-tune time.

Order matters: the list is arranged coarse -> fine (alphabet coverage, then
common words, then digits/punctuation, then longer flowing sentences) so the
earliest samples are the highest-value ones if you stop early.
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
# ^ src/ so the pipeline modules find each other, then the repo root so
#   relative data paths still resolve when run as "python3 src/x.py".
try:
    import _paths; _paths.install()
except ImportError:
    pass
# 1) Pangrams -- maximal letter coverage per sentence. Write these first.
_PANGRAMS = [
    "The quick brown fox jumps over the lazy dog.",
    "Pack my box with five dozen liquor jugs.",
    "How vexingly quick daft zebras jump!",
    "The five boxing wizards jump quickly.",
    "Sphinx of black quartz, judge my vow.",
    "Waltz, bad nymph, for quick jigs vex.",
    "Jackdaws love my big sphinx of quartz.",
    "Glib jocks quiz nymph to vex dwarf.",
    "Bright vixens jump; dozy fowl quack.",
    "Quick zephyrs blow, vexing daft Jim.",
]

# 2) Capital-letter coverage -- start each with a different capital so every
#    uppercase glyph is exercised in a natural word.
_CAPITALS = [
    "Always keep your promises.",
    "Behind every cloud is a blue sky.",
    "Careful work pays off later.",
    "Doing your best is enough.",
    "Every morning brings new hope.",
    "Find joy in small things.",
    "Good friends are hard to find.",
    "Hard work beats talent.",
    "Ideas grow when shared.",
    "Just breathe and begin again.",
    "Kindness costs you nothing.",
    "Light travels faster than sound.",
    "Music makes the long days short.",
    "Never stop being curious.",
    "Open windows let the wind in.",
    "Practice makes you better.",
    "Quiet minds think clearly.",
    "Rain washes the streets clean.",
    "Small steps lead far.",
    "Time heals most wounds.",
    "Under the bridge runs cold water.",
    "Very few things stay the same.",
    "Warm bread smells wonderful.",
    "Xavier mapped the old harbor by hand.",
    "Yellow leaves fall in autumn.",
    "Zebras gather near the river.",
]

# 2b) ALL-CAPS runs and the two letters IAM barely contains.
#
#     The pretrained base cannot write these and no amount of further
#     pretraining will fix it -- the shapes are not in the corpus. Measured on
#     iam_dataset.json (12,177 lines, 351,525 characters):
#
#         runs of 4+ consecutive capitals ...  65 occurrences, total
#         capital X ........................   4 occurrences
#         capital Z ........................   7 occurrences
#
#     which is why "VBSM" renders as "VRSeI" and a capital X comes out as a 7.
#     These lines put the missing shapes into YOUR data, where the fine-tune
#     can actually learn them. Keep them: dropping these re-breaks the project
#     name. Every character here stays inside the IAM vocabulary, so none of
#     these samples get dropped as out-of-vocabulary.
_CAPS_RUNS = [
    "VBSM writes with a pen, not pixels.",
    "The BBC and NASA both said OK.",
    "Send the RSVP to HQ before FRIDAY.",
    "MAX SPEED IS FIFTY ON THIS ROAD.",
    "Xavier fixed the X-ray box at six.",
    "Zach saw a lazy Zebra in Zone Z.",
]

# 3) Common high-frequency words -- the everyday joins the model uses most.
_COMMON = [
    "the and that have with this from they will",
    "people because through between another",
    "I think we should go there together soon.",
    "She said it was the best day ever.",
    "Could you please pass me the salt?",
    "We are going to the market this morning.",
    "He never knew how much it mattered.",
    "They walked home under the falling rain.",
    "Thank you so much for all your help.",
    "Let us meet again when the weather clears.",
]

# 4) Digits, dates, money, and punctuation in natural context.
_NUMBERS = [
    "Call me at 7 today, or wait until 9 tomorrow.",
    "The year was 1842 and 350 people came.",
    "Order numbers 12, 34, 56, 78, and 90 shipped.",
    "It cost 25 dollars (about 18 pounds).",
    "Room 4B opens at 6:30 and closes at 11:45.",
    "Add 100, 250, and 675 to reach the goal.",
    "On 3 June 2026 we signed the final papers.",
    "Pages 8-19 cover the first three chapters.",
    "It needs 2 cups, 3 eggs, 5 minutes.",
    "Flight 207 departs gate 14 at 08:05 sharp.",
]

# 5) Punctuation-heavy lines -- commas, quotes, dashes, colons, parentheses.
_PUNCTUATION = [
    'She whispered, "Wait here," and slipped away.',
    "First the rain; then, the sun came.",
    "Bring three: a coat, hat, gloves.",
    "He paused -- just for a moment -- then spoke.",
    "Is it ready? Yes! Finally, at last.",
    '"Who goes there?" the old guard called out.',
    "Apples, pears, plums (my favorites).",
    "Slow down: the road ahead is icy and narrow.",
    "We tried; we failed; we tried again, and won.",
    "Honestly? It's the kindest thing you've done.",
]

# 6) Longer flowing sentences -- realistic spacing and rhythm over a full line.
_FLOWING = [
    "The old library smelled of dust.",
    "Beyond the hills a train whistled.",
    "Her handwriting curled like water.",
    "We left before the city woke up.",
    "A candle held back the night.",
    "The garden was wild, green, alive.",
    "He counted stars until sleep came.",
    "Morning light spilled across the floor.",
    "The letter arrived late but said it.",
    "Wind chased leaves down the lane.",
    "Every road led somewhere worth seeing.",
    "She drew maps of places never seen.",
    "The river kept secrets under ice.",
    "They laughed until the candles died.",
    "A good story is never wasted.",
]

# Coverage-targeted top-up, if coverage.py has generated one. Appended rather
# than inserted so existing prompt INDICES never shift -- .collect_progress.json
# stores your position by index, and shifting it would make you rewrite or skip
# sentences you have already done.
try:
    from extra_prompts import PROMPTS as _EXTRA
except ImportError:
    _EXTRA = []

# Second targeted round (digits + `x` between two letters). Appended AFTER
# _EXTRA for the same index-stability reason.
try:
    from extra_prompts2 import PROMPTS as _EXTRA2
except ImportError:
    _EXTRA2 = []

# Third targeted round. The measured motivation: on full-alphabet text R000
# accepts 56% where the base model accepts 100%, and the gap tracks glyph
# scarcity exactly -- q 46, j 47, v 70, z 72, k 79, x 81 examples against
# e 922, t 489, s 342. Thirteen architectural, training, weight-space,
# decoding-time and sampling levers were measured and none of them can add
# information the corpus does not contain. Appended, never inserted.
try:
    from extra_prompts3 import PROMPTS as _EXTRA3
except ImportError:
    _EXTRA3 = []

# Round 4, hand-authored. coverage.py's POOL is exhausted -- with written
# sentences excluded it can offer only 20 more lines, against the ~142 needed
# for 150 examples per character. See extra_prompts4.py.
try:
    from extra_prompts4 import PROMPTS as _EXTRA4
except ImportError:
    _EXTRA4 = []

# Round 5, 2026-09-07: ordered by marginal n-gram gain against HELD-OUT English
# (src/ngram_coverage.py, 294-line merged bank). Appended, never inserted --
# .collect_progress.json stores the place by INDEX, so inserting would silently
# make him rewrite or skip sentences.
try:
    from extra_prompts5 import PROMPTS as _EXTRA5
except ImportError:
    _EXTRA5 = []

# Round 6, 2026-09-07: 1,200 real English sentences rebuilt from the IAM
# transcriptions (tools/gen_sentences.py), ordered by marginal n-gram gain
# against held-out English from what the 294-line corpus already covers.
# Natural prose on purpose -- measured, a prose line is worth 98x a pangram
# line to the retrieval route. Appended, never inserted.
try:
    from extra_prompts6 import PROMPTS as _EXTRA6
except ImportError:
    _EXTRA6 = []

PROMPTS = (
    _PANGRAMS
    + _CAPITALS
    + _CAPS_RUNS
    + _COMMON
    + _NUMBERS
    + _PUNCTUATION
    + _FLOWING
    + _EXTRA
    + _EXTRA2
    + _EXTRA3
    + _EXTRA4
    + _EXTRA5
    + _EXTRA6
)


if __name__ == "__main__":
    # Quick self-check: report coverage so the set stays "actually useful".
    chars = set("".join(PROMPTS))
    letters = set("abcdefghijklmnopqrstuvwxyz")
    upper = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    digits = set("0123456789")
    print(f"{len(PROMPTS)} prompts")
    print("missing lowercase:", "".join(sorted(letters - chars)) or "none")
    print("missing uppercase:", "".join(sorted(upper - chars)) or "none")
    print("missing digits:   ", "".join(sorted(digits - chars)) or "none")
    print("punctuation used: ", "".join(sorted(c for c in chars
                                                if not c.isalnum() and c != " ")))
