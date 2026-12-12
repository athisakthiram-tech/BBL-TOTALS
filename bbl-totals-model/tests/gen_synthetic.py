"""Generate fake Cricsheet-format T20 JSON files, only to test the pipeline end to end."""
import json, os, sys
import numpy as np

rng = np.random.default_rng(1)
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
teams = [f"Team{i}" for i in range(8)]
venues = {f"Ground{i}": f for i, f in enumerate([0.85, 0.95, 1.0, 1.0, 1.08, 1.15])}
players = {t: [dict(name=f"{t}_P{j}", id=f"{t[-1]}{j:02d}",
                    bat=max(0.3, rng.normal(1.15 - 0.06 * j, 0.15)),
                    bowl=rng.normal(1.0, 0.12) if j >= 5 else 1.4) for j in range(13)] for t in teams}
base = np.array([0.36, 0.38, 0.07, 0.005, 0.11, 0.05])  # 0,1,2,3,4,6

mno = 0
for season in range(2019, 2025):
    for k in range(40):
        t1, t2 = rng.choice(teams, 2, replace=False)
        venue = rng.choice(list(venues))
        date = f"{season}-12-{(k % 28) + 1:02d}" if k < 28 else f"{season+1}-01-{k-27:02d}"
        xi = {t: players[t][:4] + list(rng.choice(players[t][4:], 7, replace=False)) for t in (t1, t2)}
        reg = {p["name"]: p["id"] for t in xi for p in xi[t]}
        innings, target = [], None
        for inn, (bt, bw) in enumerate([(t1, t2), (t2, t1)], 1):
            bats = sorted(xi[bt], key=lambda p: -p["bat"])
            bowlers = sorted(xi[bw], key=lambda p: p["bowl"])[:6]
            st, nsi, nxt, wk, runs, overs = 0, 1, 2, 0, 0, []
            used = {p["name"]: 0 for p in bowlers}
            last = None
            for o in range(20):
                cands = [p for p in bowlers if used[p["name"]] < 4 and p["name"] != last]
                bowl = cands[rng.integers(len(cands))]; used[bowl["name"]] += 1; last = bowl["name"]
                dels, legal = [], 0
                while legal < 6:
                    b = bats[st]
                    mult = b["bat"] * bowl["bowl"] * venues[venue] * (1.25 if o >= 15 else 1.0)
                    pw = 0.045 * (2 - b["bat"]) * (1.3 if o >= 15 else 1)
                    if rng.random() < 0.04:
                        dels.append(dict(batter=b["name"], bowler=bowl["name"], non_striker=bats[nsi]["name"],
                                         runs=dict(batter=0, extras=1, total=1), extras=dict(wides=1)))
                        runs += 1; continue
                    legal += 1
                    d = dict(batter=b["name"], bowler=bowl["name"], non_striker=bats[nsi]["name"])
                    if rng.random() < pw:
                        d["runs"] = dict(batter=0, extras=0, total=0)
                        d["wickets"] = [dict(player_out=b["name"], kind="caught")]
                        dels.append(d); wk += 1
                        if wk == 10 or nxt > 10: break
                        st = nxt; nxt += 1
                    else:
                        p = base.copy(); p[4:] *= mult; p[0] /= mult; p /= p.sum()
                        r = [0, 1, 2, 3, 4, 6][rng.choice(6, p=p)]
                        d["runs"] = dict(batter=r, extras=0, total=r); dels.append(d); runs += r
                        if r % 2: st, nsi = nsi, st
                    if target and runs >= target: break
                overs.append(dict(over=o, deliveries=dels))
                st, nsi = nsi, st
                if wk == 10 or (target and runs >= target): break
            item = dict(team=bt, overs=overs, powerplays=[dict(**{"from": 0.1, "to": 5.6, "type": "mandatory"})])
            if inn == 2: item["target"] = dict(overs=20, runs=target)
            innings.append(item); target = runs + 1
        info = dict(match_type="T20", dates=[date], season=f"{season}/{str(season+1)[-2:]}", venue=venue,
                    teams=[t1, t2], overs=20, players={t: [p["name"] for p in xi[t]] for t in xi},
                    registry=dict(people=reg), toss=dict(winner=t1, decision="bat"), outcome=dict(winner=t1),
                    event=dict(name="Synthetic Bash"))
        json.dump(dict(info=info, innings=innings), open(f"{out}/{1000+mno}.json", "w")); mno += 1
print("wrote", mno, "matches")
