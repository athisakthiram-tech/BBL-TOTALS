"""
Step 1: Parse Cricsheet JSON match files into flat tables.

Usage:
    python parse_cricsheet.py <folder_with_json_files> [<more folders>...] --out processed

Creates in --out:
    deliveries.parquet   one row per delivery (wides/no-balls included)
    matches.parquet      one row per match
    lineups.parquet      playing XIs in listed order (used as batting order)
"""
import argparse
import glob
import json
import os

import pandas as pd

# Dismissals that are NOT credited to the bowler
NON_BOWLER_WICKETS = {"run out", "retired hurt", "retired out", "retired not out",
                      "obstructing the field", "handled the ball", "timed out"}
# Dismissals that do not end the batter's innings for modelling purposes
NOT_REAL_WICKETS = {"retired hurt", "retired not out"}


def outcome_class(is_wide, is_nb, is_wicket, runs_total):
    """Classes the per-ball model predicts: 0,1,2,3,4,6,W (wicket), X (wide/no-ball)."""
    if is_wide or is_nb:
        return "X"
    if is_wicket:
        return "W"
    if runs_total >= 6:
        return "6"
    if runs_total == 5:
        return "4"
    return str(runs_total)


def parse_file(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    info = d["info"]
    if info.get("match_type") not in ("T20", "IT20"):
        return None
    mid = os.path.splitext(os.path.basename(path))[0]
    reg = info.get("registry", {}).get("people", {})
    pid = lambda name: reg.get(name, name)  # stable Cricsheet ID, falls back to name
    teams = info["teams"]
    date = info["dates"][0]
    venue = info.get("venue")
    outcome = info.get("outcome", {})

    match = dict(
        match_id=mid, date=date, season=str(info.get("season")), venue=venue,
        city=info.get("city"), event=info.get("event", {}).get("name"),
        team1=teams[0], team2=teams[1],
        toss_winner=info.get("toss", {}).get("winner"),
        toss_decision=info.get("toss", {}).get("decision"),
        winner=outcome.get("winner"), result=outcome.get("result"),
        method=outcome.get("method"), overs=info.get("overs", 20),
        gender=info.get("gender"), team_type=info.get("team_type"),
    )

    lineups = []
    for team, plist in info.get("players", {}).items():
        for i, name in enumerate(plist):
            lineups.append(dict(match_id=mid, team=team, order=i, player=name, player_id=pid(name)))

    rows = []
    for inn_no, inn in enumerate(d.get("innings", []), 1):
        if inn.get("super_over") or inn_no > 2:
            continue
        team = inn["team"]
        bowl_team = [t for t in teams if t != team][0]
        target = inn.get("target", {}).get("runs")
        target_balls = int(round(inn.get("target", {}).get("overs", match["overs"]) * 6)) if target else None
        pp_overs = set()
        for p in inn.get("powerplays", []):
            pp_overs.update(range(int(p["from"]), int(p["to"]) + 1))
        legal = 0
        for ov in inn.get("overs", []):
            o = ov["over"]
            for dl in ov["deliveries"]:
                ex = dl.get("extras", {})
                is_wide = "wides" in ex
                is_nb = "noballs" in ex
                wk = [w for w in dl.get("wickets", []) if w.get("kind") not in NOT_REAL_WICKETS]
                is_wicket = len(wk) > 0
                rt = dl["runs"]["total"]
                rows.append(dict(
                    match_id=mid, date=date, venue=venue, innings=inn_no,
                    bat_team=team, bowl_team=bowl_team, over=o, legal_idx=legal,
                    batter=pid(dl["batter"]), bowler=pid(dl["bowler"]),
                    non_striker=pid(dl["non_striker"]),
                    runs_batter=dl["runs"]["batter"], runs_extras=dl["runs"]["extras"],
                    runs_total=rt, byes=ex.get("byes", 0) + ex.get("legbyes", 0),
                    is_wide=is_wide, is_nb=is_nb, is_wicket=is_wicket,
                    player_out=pid(wk[0]["player_out"]) if is_wicket else None,
                    bowler_wicket=is_wicket and wk[0].get("kind") not in NON_BOWLER_WICKETS,
                    in_pp=o in pp_overs if pp_overs else o < 6,
                    target=target, target_balls=target_balls,
                    y=outcome_class(is_wide, is_nb, is_wicket, rt),
                ))
                if not (is_wide or is_nb):
                    legal += 1
    return match, lineups, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", default="processed")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    M, L, R = [], [], []
    files = [f for folder in a.folders for f in glob.glob(os.path.join(folder, "*.json"))]
    for f in sorted(files):
        try:
            res = parse_file(f)
        except Exception as e:  # malformed file: skip, but say so
            print(f"skip {f}: {e}")
            continue
        if res:
            M.append(res[0]); L += res[1]; R += res[2]
    matches = pd.DataFrame(M).drop_duplicates("match_id")
    dels = pd.DataFrame(R)
    dels["date"] = pd.to_datetime(dels["date"])
    matches["date"] = pd.to_datetime(matches["date"])
    matches.to_parquet(os.path.join(a.out, "matches.parquet"), index=False)
    pd.DataFrame(L).to_parquet(os.path.join(a.out, "lineups.parquet"), index=False)
    dels.to_parquet(os.path.join(a.out, "deliveries.parquet"), index=False)
    print(f"{len(matches)} matches, {len(dels)} deliveries -> {a.out}/")


if __name__ == "__main__":
    main()
