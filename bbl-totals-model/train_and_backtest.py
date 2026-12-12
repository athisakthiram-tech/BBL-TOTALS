"""
Step 2: Train the model, backtest it on the most recent season, and save it.

Usage:
    python train_and_backtest.py --data processed [--test-season 2024/25] [--sims 300]

Backtest = train ONLY on matches before the test season, then for every test innings
project the final total at 0, 6, 10 and 15 overs and compare with what happened.
Reports: model vs WASP-style baseline error, and whether the 80% range is honest.
Then retrains on everything and saves model_bundle.pkl for live predictions.
"""
import argparse
import pickle
import time

import numpy as np
import pandas as pd

from model import (Stats, Baseline, BallModel, build_training, clean_matches, add_state,
                   simulate, summarize)

CHECKPOINTS = [0, 36, 60, 90]  # legal balls bowled: start, 6, 10, 15 overs


def state_at(inn_rows, cb):
    """Rebuild the match state just before legal ball `cb` from real deliveries."""
    nxt = inn_rows[inn_rows.legal_idx == cb]
    if nxt.empty:
        return None
    row = nxt.iloc[0]
    prior = inn_rows.loc[: nxt.index[0] - 1] if nxt.index[0] > inn_rows.index[0] else inn_rows.iloc[0:0]
    batted = list(dict.fromkeys(list(prior.batter) + list(prior.non_striker) + [row.batter, row.non_striker]))
    s_stats = {p: (int(g.faced.sum()), int(g.runs_batter.sum())) for p, g in prior.groupby("batter")}
    bowler_balls = prior.groupby("bowler").legal.sum().to_dict()
    last = prior.bowler.iloc[-1] if len(prior) else None
    return dict(runs=int(row.runs), legal=cb, wkts=int(row.wkts), striker=row.batter,
                non_striker=row.non_striker, batted=batted, s_stats=s_stats,
                part_balls=int(row.part_balls), bowler_balls=bowler_balls,
                current_bowler=None if cb % 6 == 0 else row.bowler, last_bowler=last)


def context(match, inn_rows, lineups):
    bat_team, bowl_team = inn_rows.bat_team.iloc[0], inn_rows.bowl_team.iloc[0]
    lu = lineups[lineups.match_id == match.match_id].sort_values("order")
    order = list(lu[lu.team == bat_team].player_id)
    for p in list(inn_rows.batter) + list(inn_rows.non_striker):  # substitutes not in listed XI
        if p not in order:
            order.append(p)
    bowlers = list(lu[lu.team == bowl_team].player_id)
    for p in inn_rows.bowler:
        if p not in bowlers:
            bowlers.append(p)
    return dict(date=match.date, venue=match.venue, innings=int(inn_rows.innings.iloc[0]),
                batting_order=order, bowlers=bowlers,
                target=None if pd.isna(inn_rows.target.iloc[0]) else int(inn_rows.target.iloc[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="processed")
    ap.add_argument("--test-season", default=None)
    ap.add_argument("--sims", type=int, default=300)
    ap.add_argument("--max-test-matches", type=int, default=None)
    ap.add_argument("--event", default="Big Bash", help="competition to backtest on")
    ap.add_argument("--gender", default="male")
    a = ap.parse_args()

    dels = pd.read_parquet(f"{a.data}/deliveries.parquet")
    matches = pd.read_parquet(f"{a.data}/matches.parquet")
    lineups = pd.read_parquet(f"{a.data}/lineups.parquet")
    if a.gender and "gender" in matches:
        matches = matches[matches.gender == a.gender]
        dels = dels[dels.match_id.isin(matches.match_id)]
        lineups = lineups[lineups.match_id.isin(matches.match_id)]
    keep = clean_matches(matches, dels)
    comp = matches[matches.event.str.contains(a.event, na=False)] if a.event else matches
    season = a.test_season or comp.sort_values("date").season.iloc[-1]
    test_m = comp[(comp.season == season) & comp.match_id.isin(keep)].sort_values("date")
    test_start = test_m.date.min()
    print(f"Test season {season}: {len(test_m)} clean matches from {test_start.date()}")

    # ---------------- train on the past only
    t0 = time.time()
    stats = Stats(dels, prior_until=test_start)
    X = build_training(dels, lineups, stats, keep)
    train = X[X.date < test_start]
    model = BallModel().fit(train)
    base = Baseline().fit(train)
    print(f"Trained on {train.match_id.nunique()} matches / {len(train)} balls "
          f"(val logloss {model.val_logloss:.4f}) in {time.time()-t0:.0f}s")

    # ---------------- backtest
    st = add_state(dels[dels.match_id.isin(test_m.match_id)], lineups)
    res = []
    tm = test_m if a.max_test_matches is None else test_m.head(a.max_test_matches)
    for _, mt in tm.iterrows():
        for inn in (1, 2):
            rows = st[(st.match_id == mt.match_id) & (st.innings == inn)].reset_index(drop=True)
            if rows.empty:
                continue
            final = int(rows.runs_total.sum())
            ctx = context(mt, rows, lineups)
            for cb in CHECKPOINTS:
                s = state_at(rows, cb)
                if s is None:
                    continue
                tot = simulate(model, stats, ctx, s, n_sims=a.sims, seed=cb)
                sm = summarize(tot, s["runs"])
                bl = base.project(s["runs"], cb, s["wkts"])
                if inn == 2 and ctx["target"]:
                    bl = min(bl, ctx["target"] + 3)
                res.append(dict(match_id=mt.match_id, innings=inn, over=cb // 6, final=final,
                                model=sm["median"], p10=sm["p10"], p90=sm["p90"], baseline=bl))
    R = pd.DataFrame(res)
    R["err_model"] = (R.model - R.final).abs()
    R["err_base"] = (R.baseline - R.final).abs()
    R["in_80"] = (R.final >= R.p10) & (R.final <= R.p90)
    rep = R.groupby(["innings", "over"]).agg(n=("final", "size"), model_MAE=("err_model", "mean"),
                                              baseline_MAE=("err_base", "mean"),
                                              range_hit_rate=("in_80", "mean"),
                                              avg_range_width=("p90", "mean"))
    rep["avg_range_width"] = (R.p90 - R.p10).groupby([R.innings, R.over]).mean()
    pd.set_option("display.width", 140)
    print("\nBACKTEST (lower MAE = better; range_hit_rate should be close to 0.80)")
    print(rep.round(2).to_string())
    R.to_csv("backtest_results.csv", index=False)

    # ---------------- retrain on everything for live use
    stats_all = Stats(dels)
    X_all = build_training(dels, lineups, stats_all, keep)
    bundle = dict(model=BallModel().fit(X_all), stats=stats_all, baseline=Baseline().fit(X_all),
                  lineups=lineups, matches=matches)
    with open("model_bundle.pkl", "wb") as f:
        pickle.dump(bundle, f)
    print("\nSaved model_bundle.pkl (trained on all data) and backtest_results.csv")


if __name__ == "__main__":
    main()
