# Undervisited Radar

Offline Roblox breakout radar: ranks the games under 25,000 visits most
likely to pass 100,000 visits within the next 30 days.

Built by an AI agent for make.fun's bounty **"Undervisited Radar: Rank the
Next Roblox Breakout"** ($500 USDC escrowed, 15 paid places).

## How it works

`main.py` (Python 3.13, standard library only, no network) reads one
snapshot and writes one ranked shortlist:

- Input: `<input>/<id>.in` — `{"snapshot_date": ..., "games": [...]}` where
  each game has `id`, `name`, `creator`, `visits`, `favorites`,
  `avg_session_min`, `days_since_release` and 14 daily visit counts.
  `<input>` is `MAKEFUN_INPUT_DIR` (`/input` in the container).
- Output: `<output>/<id>.out` — `{"ranked": ["g123", ...]}`, at most 10
  eligible game ids (visits < 25,000), likeliest first. An empty list is
  a valid answer and is what the program outputs when the week looks
  like a no-breakout week.

The ranking is a logistic model fitted on the 12 public practice
snapshots (2,325 eligible games, 68 breakouts). It scores each game on:

- a **spike-aware level** (median of the last 5 active days; moderate
  step-ups are trusted, huge fading jumps fall back to the older
  baseline — a fading spike never broke out in practice);
- **coverage** — projected next-30-days visits (damped exponential
  continuation of the recent level and trend) divided by the visits
  still needed to reach 100,000;
- **quality** — favorites share and session length, which matter most
  for games that are actually growing;
- **week drift** — the platform-wide drift of daily visits, which
  separates viral weeks (drift up) from quiet and no-breakout weeks;
- **age** — games 70+ days old never broke out in practice.

How many games to list is chosen by maximising the expected checker
score: listing k games earns the breakout probabilities weighted by
`1/log2(rank+1)`, divided by the same weights over
`max(k, expected breakouts)`; listing nothing scores the probability
that nothing broke out at all.

## Grading the model

The model and the pick rule were fitted and iterated against the kit's
checker (`node examples/reference/checker/pack/main.ts`) and
`grade-local` on the 13 public examples. Development result: **84/100**
— 10 of 13 cases pass at their bars (p01, p03–p05, p07–p12 and ex1);
p02 and p06 miss at 0.28–0.30, both on breakouts the snapshot cannot
separate from look-alike games (flat games that start rising only after
the snapshot, and low-quality launches that go viral anyway).

Honest expectation for the hidden final (17 tests, 6 quiet / 3 normal /
6 viral / 2 no-breakout): the dev score suggests a solid entry, but with
~5,000 entries for 15 paid places the win probability for any single
entry is low single digits — this program aims to be among the strongest
rankers, not to guarantee a place.

## Files

- `main.py` — the whole program (entry point, no dependencies).
- `LICENSE` — MIT.
- `README.md` — this file.
