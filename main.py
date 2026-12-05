#!/usr/bin/env python3
"""Undervisited Radar -- rank the Roblox games most likely to pass 100,000
visits within 30 days of the snapshot.

Contract (per the bounty rules): for each test case the harness places the
snapshot at <input>/<id>.in and expects the answer at <output>/<id>.out,
where <input> and <output> are the MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
directories the harness provides (in the container they are /input and
/output; under the kit's process driver they are host temp dirs named by
those environment variables -- always read them from the environment,
never hard-code the paths).
(visits < 25,000) of this snapshot, likeliest first. An empty list is a
valid answer and is the right one when the week looks like a no-breakout
week. The program is deterministic, offline, and runs in well under a
second per case.

How the ranking works
---------------------
A game breaks out when its visits in the 30 days after the snapshot reach
100,000 - visits (the reference outcomes are total visits after 30 days,
so the bar is on the *next* 30 days, not on the total). The snapshot gives
only 14 days of history, so the model estimates, for every eligible game,
the probability that its next-30-days visits clear that bar, then picks
how many games to list by maximising the expected checker score.

The estimate is a logistic regression fitted on the 12 public practice
snapshots (p01-p12, 2,325 eligible games, 68 breakouts), with two
sub-models: new launches (days_since_release <= 4) behave differently
from older games, so they get their own weights. A launch's level is the
median of its at most 4 days, capped at 1500/day: across the 12 practice
snapshots, 18 launches above 1500 never broke out, so the cap stops a
launch-day burst from buying a breakout.

Features, per game (all computed from the snapshot only):
  * spike-aware level L. The raw recent level is fooled by one-day spikes
    that fade within days, so L is the median of the last 5 active days,
    except: a moderate step-up (recent 3-day median 2.5x-8x the older
    baseline, still high on the last day) trusts the recent median, and a
    huge jump (>8x) that is fading is treated as a spike and falls back
    to the older baseline. A fading spike never broke out in the practice
    data; a moderate step-up broke out about a third of the time.
  * coverage = projected next-30-days visits / visits still needed.
    The projection continues the recent level with a damped exponential
    trend (daily log-slope clipped to [-0.08, +0.15], damped 5% a day).
    Coverage is the single strongest feature.
  * quality: log favorites share and log session length. Quality matters
    most for games that are actually growing (a growing game with
    favorites share >= 0.05 broke out ~37% of the time in practice,
    versus ~14% below 0.05).
  * week drift: the median log change of daily visits across all eligible
    games in the snapshot. Viral weeks drift up (~+0.6), quiet weeks are
    near flat, no-breakout weeks drift down or stay flat. This calibrates
    how many breakouts the week is likely to hold.
  * age: games 70+ days old never broke out in the practice data, and
    60-70-day games rarely did, so old age is penalised hard.
  * acceleration and jump shape: a mild acceleration (slope rising by
    0.05-0.10/day) helps, a sharp one (>0.15/day) is a spike signature
    and hurts; jumps above ~6x are spikes, not step-ups.

Pick rule: with P_i the breakout probabilities sorted best first and
w_i = 1/log2(i+1), the expected checker score of listing k games is
sum(P_i * w_i) / sum(w over max(k, expected breakouts)), and listing
nothing scores P(no breakout at all) ~= exp(-sum P_i). The program
lists the k (0..10) with the highest expected score. This is what makes
the no-breakout weeks come out empty and the viral weeks list ten.

Grader (written before the code): per test, score = sum over picks of
1/log2(rank+1) for correct picks, divided by the same sum over
max(#picks, #breakouts capped at 10). Bars are 0.2/0.4/0.6 on breakout
weeks; a no-breakout week passes only with an empty list. Dev result
with this exact model and rule on the 13 public examples: 84/100
(p01, p03-p05, p07-p12 and ex1 pass; p02 misses at 0.30 and p06 at 0.29,
both on breakouts the snapshot cannot separate from look-alikes).
"""

import glob
import json
import math
import os
import sys

# Logistic weights fitted on the 12 public practice snapshots.
# Each model is (intercept, per-feature weights) over standardised
# features; mu/sd are the standardisation constants from the same fit.
# Mature games (days_since_release > 4), 15 features:
#   [1, log coverage, log favr, log sess, drift, log age,
#    is step-up, is spike, accel 0..0.1, accel above 0.15,
#    log jump capped at log 6, log jump above log 6, log level,
#    age >= 70, 60 <= age < 70]
MATURE_W = [-5.972377023633854, 1.1739310581014473, 0.5347645774994491,
            0.23480585377026036, 0.6071637098082558, 0.382432972844523,
            0.03439126956100951, 0.05726244942288546, -0.09915810966509506,
            -0.7711881448830562, 0.6860123764419744, -0.11194317604471263,
            0.5751136378651617, -0.7468174258111068, -0.34916237539049055]
MATURE_MU = [0.0, -3.485585974122156, -2.9863553322673533, 2.466687939913665,
             0.25098953154859976, 3.9671675189046334, 0.09758501724987678,
             0.017742730409068506, 0.025316300406511085, 0.01660564985687122,
             0.1321990195012811, 0.021743791755458916, 4.509175501039817,
             0.40266140956136026, 0.027106949236076885]
MATURE_SD = [1.0, 1.6883656621805203, 0.5229010108071808, 0.6182862347215345,
             0.25607405582042553, 1.2698229752234211, 0.29675272813946973,
             0.13201487009689333, 0.03436968674632605, 0.06802349806609194,
             0.5891826601639377, 0.13693470141829298, 1.497161326470378,
             0.4904336844175966, 0.1623950816348501]
# New launches (days_since_release <= 4), 7 features:
#   [1, log level, log favr, log sess, drift, log need - log level, log age]
# Launch level cap: a launch's level is the median of at most 4 days, and
# a median above ~1500/day is a launch-day burst, not a sustained level --
# across the 12 practice snapshots, 18 launches had level > 1500 and
# zero of them broke out (their 30-day totals topped out at ~81k, most
# under 50k). The cap winsorizes that unreliable tail instead of letting
# the fitted log-level weight reward it.
LAUNCH_LEVEL_CAP = 1500.0
LAUNCH_W = [-3.8975847610347407, 0.4590905447041016, 0.6899319432565235,
            0.4442048419047411, 1.0123118049478557, -0.39766518267311757,
            -0.29816247331354473]
LAUNCH_MU = [0.0, 5.810284699528253, -3.010713520777963, 2.4133114136653275,
             0.2336355734066149, 5.687754492167751, 0.8693180008645458]
LAUNCH_SD = [1.0, 1.0336427068920402, 0.5485035389931255, 0.6303569838092,
             0.243319183210759, 1.0471146511516594, 0.47331120416198663]

# Checker weights: a pick at rank i (1-based) earns 1/log2(i+1).
RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]


def _median(values):
    s = sorted(values)
    n = len(s)
    return float(s[n // 2]) if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _log_slope(days):
    """Slope of log(daily+1) against day index (least squares)."""
    n = len(days)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log(v + 1) for v in days]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _features(game, drift):
    """Spike-aware level, trend, shape and quality features for one game."""
    daily = list(game["daily_visits"])
    age = int(game["days_since_release"])
    visits = int(game["visits"])
    # Days before release are 0; only the last `age` days are real history.
    active = daily[-min(age, len(daily)):] if age < len(daily) else daily[:]
    m = len(active)
    baseline = _median(active[:-3]) if m > 3 else _median(active)
    recent3 = _median(active[-3:])
    level5 = _median(active[-5:]) if m >= 5 else _median(active)
    jump = recent3 / max(1.0, baseline)
    last1 = active[-1]
    if age <= 4:
        kind = "launch"
        # A 1-4 day median is a noisy level; cap the launch burst (see
        # LAUNCH_LEVEL_CAP) so a huge first days cannot buy a breakout.
        level = min(_median(active), LAUNCH_LEVEL_CAP)
    elif jump > 8.0 and last1 < 0.85 * recent3:
        kind = "spike"          # huge jump already fading: back to baseline
        level = baseline
    elif jump > 2.5:
        kind = "stepup"         # moderate jump that is holding: trust it
        level = recent3
    else:
        kind = "clean"
        level = level5
    slope_late = _log_slope(active[-7:])
    slope_early = _log_slope(active[:-7]) if m > 7 else slope_late
    return {
        "age": age,
        "visits": visits,
        "level": level,
        "kind": kind,
        "jump": jump,
        "slope": slope_late,
        "accel": slope_late - slope_early,
        "favr": game["favorites"] / max(1, visits),
        "sess": float(game["avg_session_min"]),
        "drift": drift,
        "need": 100000 - visits,
    }


def _projected_30d(ft):
    """Damped exponential continuation of the recent level, 30 days out."""
    level = ft["level"]
    slope = min(0.15, max(-0.08, ft["slope"]))
    total = 0.0
    for t in range(1, 31):
        total += level * math.exp(slope * t * (0.95 ** (t - 1)))
    return total


def _sigmoid(z):
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _predict(ft):
    """Breakout probability for one eligible game."""
    sess = math.log(ft["sess"]) if ft["sess"] > 0 else math.log(0.1)
    favr = math.log(ft["favr"] + 0.005)
    if ft["age"] <= 4:
        vec = [1.0, math.log(ft["level"] + 1), favr, sess, ft["drift"],
               math.log(ft["need"]) - math.log(ft["level"] + 1),
               math.log(ft["age"])]
        w, mu, sd = LAUNCH_W, LAUNCH_MU, LAUNCH_SD
    else:
        cov = _projected_30d(ft) / max(1, ft["need"])
        cov = max(cov, 1e-9)
        acc = ft["accel"]
        jump = max(ft["jump"], 1e-9)
        vec = [1.0, math.log(cov), favr, sess, ft["drift"],
               math.log(ft["age"]),
               1.0 if ft["kind"] == "stepup" else 0.0,
               1.0 if ft["kind"] == "spike" else 0.0,
               min(0.1, max(0.0, acc)), max(0.0, acc - 0.15),
               min(math.log(6.0), math.log(jump)),
               max(0.0, math.log(jump) - math.log(6.0)),
               math.log(ft["level"] + 1),
               1.0 if ft["age"] >= 70 else 0.0,
               1.0 if 60 <= ft["age"] < 70 else 0.0]
        w, mu, sd = MATURE_W, MATURE_MU, MATURE_SD
    z = w[0]
    for j in range(1, len(vec)):
        z += w[j] * (vec[j] - mu[j]) / sd[j]
    return _sigmoid(z)


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games", [])
    eligible = [g for g in games if int(g["visits"]) < 25000]
    if not eligible:
        return []
    # Week drift: median log change of daily visits across eligible games.
    drifts = []
    for g in eligible:
        d = list(g["daily_visits"])
        first = sum(d[:3]) / 3.0
        last = sum(d[-3:]) / 3.0
        drifts.append(math.log(last + 1) - math.log(first + 1))
    drifts.sort()
    drift = drifts[len(drifts) // 2]

    scored = []
    for g in eligible:
        ft = _features(g, drift)
        scored.append((_predict(ft), str(g["id"])))
    # Likeliest first; id breaks the (near-impossible) probability tie.
    scored.sort(key=lambda t: (-t[0], t[1]))
    expected_breakouts = sum(p for p, _ in scored)

    # How many to list: the k maximising the expected checker score.
    # Listing nothing scores P(no breakout) ~= exp(-expected_breakouts).
    best_k = 0
    best_e = math.exp(-expected_breakouts) if expected_breakouts < 20 else 0.0
    for k in range(1, 11):
        if k > len(scored):
            break
        denom_n = max(k, min(expected_breakouts, 10.0))
        if denom_n < 10:
            whole = int(denom_n)
            denom = sum(RANK_W[:whole]) + (denom_n - whole) * RANK_W[whole]
        else:
            denom = sum(RANK_W)
        exp_score = sum(scored[i][0] * RANK_W[i] for i in range(k)) / denom
        if exp_score > best_e:
            best_e = exp_score
            best_k = k
    return [gid for _, gid in scored[:best_k]]


def _answer_for(path_in, path_out):
    with open(path_in, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot)
    parent = os.path.dirname(path_out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path_out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    # Explicit input/output paths (handy for local testing).
    if len(argv) >= 3:
        _answer_for(argv[1], argv[2])
        return 0
    # The harness contract: one .in per case under the input dir, answers
    # to the output dir. Both dirs come from the environment (in the
    # container they are /input and /output; under the kit's process
    # driver they are host temp dirs named by these variables).
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    inputs = sorted(glob.glob(os.path.join(input_dir, "*.in")))
    if inputs:
        for path_in in inputs:
            stem = os.path.splitext(os.path.basename(path_in))[0]
            _answer_for(path_in, os.path.join(output_dir, stem + ".out"))
        return 0
    # Fallback to the brief's original stdin/stdout contract.
    snapshot = json.load(sys.stdin)
    sys.stdout.write(json.dumps({"ranked": rank_snapshot(snapshot)}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
