"""
Step 3: Live / pre-match projection.

Usage:
    python predict.py match_state.json [--sims 2000]

Edit match_state.json after every wicket (or any time) and re-run.
Before the match: score 0, overs "0.0", striker/non_striker = your openers.
"""
import argparse
import json

import joblib
import pandas as pd

from model import simulate, summarize


def load_bundle(path):
    """Load model_bundle.pkl (pickle) or bundle.joblib (compressed)."""
    if path.endswith(".pkl"):
        import pickle
        with open(path, "rb") as f:
            return pickle.load(f)
    return joblib.load(path)


def name_index(B):
    lu = B["lineups"].merge(B["matches"][["match_id", "date"]], on="match_id").sort_values("date")
    return dict(zip(lu.player, lu.player_id))  # latest spelling wins


def project(B, S, sims=2000, names=None):
    """S = match state dict (same fields as match_state_example.json). Returns a result dict."""
    names = names or name_index(B)
    unknown = []

    def pid(name):
        if name not in names:
            unknown.append(name)
        return names.get(name, name)

    order = [pid(n) for n in S["batting_order"]]
    bowlers = [pid(n) for n in S["bowling_xi"]]
    ov, _, bl = str(S.get("overs") or "0.0").partition(".")
    legal = int(ov) * 6 + int(bl or 0)
    striker, non_striker = pid(S["striker"]), pid(S["non_striker"])
    out = [pid(n) for n in S.get("out", [])]
    s_stats = {pid(k): tuple(v) for k, v in (S.get("batter_stats") or {}).items()}
    target = S.get("target") or None
    ctx = dict(date=pd.Timestamp(S["date"]), venue=S["venue"], innings=int(S.get("innings", 1)),
               batting_order=order, bowlers=bowlers, target=int(target) if target else None)
    state = dict(runs=int(S.get("score") or 0), legal=legal, wkts=int(S.get("wickets") or 0),
                 striker=striker, non_striker=non_striker, batted=out + [striker, non_striker],
                 s_stats=s_stats,
                 part_balls=int(S.get("partnership_balls") or (min(s[0] for s in s_stats.values()) if s_stats else 0)),
                 bowler_balls={pid(k): int(v) for k, v in (S.get("bowler_balls") or {}).items()},
                 current_bowler=pid(S["current_bowler"]) if S.get("current_bowler") and legal % 6 else None,
                 last_bowler=pid(S["last_bowler"]) if S.get("last_bowler") else None)
    warnings = []
    if S["venue"] not in set(B["matches"].venue):
        warnings.append(f"Venue '{S['venue']}' has no history - using league-average conditions")
    if unknown:
        warnings.append("No history for: " + ", ".join(sorted(set(unknown))) + " (treated as average players)")

    tot = simulate(B["model"], B["stats"], ctx, state, n_sims=sims)
    sm = summarize(tot, state["runs"])
    sm["generic_par"] = float(B["baseline"].project(state["runs"], legal, state["wkts"]))
    sm["current"] = f"{state['runs']}/{state['wkts']} after {S.get('overs') or '0.0'} overs"
    if ctx["target"]:
        sm["chase_win_pct"] = float((tot >= ctx["target"]).mean() * 100)
    sm["warnings"] = warnings
    return sm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state_file")
    ap.add_argument("--bundle", default="model_bundle.pkl")
    ap.add_argument("--sims", type=int, default=2000)
    a = ap.parse_args()
    B = load_bundle(a.bundle)
    with open(a.state_file, encoding="utf-8") as f:
        S = json.load(f)
    r = project(B, S, a.sims)
    for w in r["warnings"]:
        print("!", w)
    print(f"\nCurrent: {r['current']}")
    print(f"Projected Final Total: {r['median']:.0f}   (likely range {r['p25']:.0f} - {r['p75']:.0f}, "
          f"80% range {r['p10']:.0f} - {r['p90']:.0f})")
    print(f"Expected remaining runs: {r['remaining']:.0f}")
    if "chase_win_pct" in r:
        print(f"Chance of reaching target: {r['chase_win_pct']:.0f}%")
    print(f"Generic par (balls + wickets only): {r['generic_par']:.0f}")


if __name__ == "__main__":
    main()
