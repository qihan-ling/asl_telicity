"""
Response times and rewatching, one row per trial, from the web experiment's data files.

  python tools/trial_timing.py path/to/pilot_results/*.json --out trial_timing.csv

Columns (all times in ms)
  meaning_rt        meaning page shown -> Continue pressed
  meaning_rt_ratio  meaning_rt / the participant's own mean meaning_rt on the practice trials (which always show the
                    correct meaning); < 1 = read faster than in practice. Main reading-time measure.
  views             times the sign video was played (1 + replays); replays = views - 1
  watch_ms          video first started -> "I'm ready to sign" pressed (includes all replays)
  start_latency     recording screen shown -> "Start recording" pressed, first attempt (countdown excluded)
  review_ms         end of the submitted recording -> "Confirm & submit" pressed (watching their own clip)
  attempts          recordings made (1 + "Start over" presses)
  sign_rec_ms       length of the submitted recording
  trial_ms          trial start (meaning page) -> trial end
Duplicate sessions (same sessionId) are counted once.
(The decision time after the last viewing was dropped on Dec 2: no condition effect, and it mostly
reflects rewatching and interface time.)
Spill-over check (also written to <out>_spillover.csv): per participant, meaning_rt_ratio on critical trial 1
and trial 2 and the change (trial 2 - trial 1); per condition, the medians. Spill-over from noticing a mismatch
would show as the opposite group's ratio rising (or not falling) from trial 1 to trial 2 while the correct and
same groups stay flat or fall.
"""
import argparse, csv, json, os, statistics as st
from datetime import datetime

COLS = ["meaning_rt", "meaning_rt_ratio", "views", "watch_ms", "start_latency", "review_ms", "attempts", "sign_rec_ms", "trial_ms"]


def iso(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def trial_row(sess, t):
    stim, rec, m = t["stimulus"], t["recording"], t.get("meaning") or {}
    plays = stim.get("plays") or []
    countdown = (sess.get("config", {}).get("recording", {}) or {}).get("countdownSec", 3) * 1000
    first_rec = rec["discarded"][0]["recordedAt"] if rec.get("discarded") else rec.get("recordedAt")
    return {
        "participant": sess.get("participantId"), "file": None, "condition": sess.get("meaningCondition"),
        "block": t.get("block", "critical"), "order": t.get("blockIndex", t["index"]) + 1,
        "item": t["item"]["id"], "telicity": t["item"].get("telicity"),
        "meaning_shown": m.get("shown"),
        "believed_telicity": ({"telic": "atelic", "atelic": "telic"}.get(t["item"].get("telicity"))
                              if sess.get("meaningCondition") == "opposite" and t.get("block") != "practice"
                              else t["item"].get("telicity")),
        "meaning_rt": m.get("rtMs"),
        "meaning_rt_ratio": None,  # filled in main() once the practice baseline is known
        "views": stim.get("totalPlays"),
        "watch_ms": stim.get("readyAt"),
        "start_latency": first_rec - countdown if first_rec is not None else None,
        "review_ms": rec["submittedAt"] - (rec["recordedAt"] + rec["durationMs"]) if rec.get("submittedAt") is not None else None,
        "attempts": rec.get("attempts"),
        "sign_rec_ms": rec.get("durationMs"),
        "trial_ms": round((iso(t["endedAt"]) - iso(t["startedAt"])).total_seconds() * 1000) if t.get("endedAt") else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, seen = [], set()
    for path in sorted(a.files):
        s = json.load(open(path))
        if s.get("sessionId") in seen:
            continue
        seen.add(s.get("sessionId"))
        for t in s["trials"]:
            r = trial_row(s, t)
            r["file"] = os.path.basename(path)
            rows.append(r)
    for pid in {r["participant"] for r in rows}:   # practice baseline per participant
        prs = [r["meaning_rt"] for r in rows if r["participant"] == pid and r["block"] == "practice" and r["meaning_rt"]]
        base = st.mean(prs) if prs else None
        for r in rows:
            if r["participant"] == pid and base and r["meaning_rt"] is not None:
                r["meaning_rt_ratio"] = round(r["meaning_rt"] / base, 3)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def summary(label, rs):
        out = [f"{label:28} n={len(rs):2}"]
        for k in COLS:
            vals = [r[k] for r in rs if r[k] is not None]
            if not vals:
                out.append(f"{k} –")
            elif k in ("views", "attempts", "meaning_rt_ratio"):
                out.append(f"{k} {st.mean(vals):.2f}")
            else:
                out.append(f"{k} {st.median(vals) / 1000:.1f}s")
        print("  ".join(out))

    print(f"wrote {a.out} ({len(rows)} trials, {len(seen)} sessions)\nmedians (counts: means)")
    summary("practice", [r for r in rows if r["block"] == "practice"])
    crit = [r for r in rows if r["block"] != "practice"]
    summary("critical", crit)
    for c in ("correct", "same", "opposite"):
        for tel in ("telic", "atelic"):
            summary(f"  {c} / {tel} sign", [r for r in crit if r["condition"] == c and r["telicity"] == tel])

    print("\nspill-over check: meaning_rt_ratio (critical / own practice mean), trial 1 -> trial 2")
    srows = []
    for c in ("correct", "same", "opposite"):
        ch = []
        for pid in sorted({r["participant"] for r in crit if r["condition"] == c}):
            o = {r["order"]: r for r in crit if r["participant"] == pid}
            if 1 in o and 2 in o and o[1]["meaning_rt_ratio"] is not None and o[2]["meaning_rt_ratio"] is not None:
                r1, r2 = o[1]["meaning_rt_ratio"], o[2]["meaning_rt_ratio"]
                ch.append(dict(participant=pid, condition=c, item_1=o[1]["item"], item_2=o[2]["item"],
                               ratio_1=r1, ratio_2=r2, change=round(r2 - r1, 3)))
        srows += ch
        if ch:
            print(f"  {c:9} n={len(ch)}  trial 1 {st.median(x['ratio_1'] for x in ch):.2f}  trial 2 {st.median(x['ratio_2'] for x in ch):.2f}"
                  f"  change {st.median(x['change'] for x in ch):+.2f}  (rose {sum(x['change'] > 0 for x in ch)}/{len(ch)})")
    if srows:
        sp = (a.out[:-4] if a.out.endswith(".csv") else a.out) + "_spillover.csv"
        with open(sp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(srows[0].keys()))
            w.writeheader()
            w.writerows(srows)
        print(f"  per participant: {sp}")

if __name__ == "__main__":
    main()
