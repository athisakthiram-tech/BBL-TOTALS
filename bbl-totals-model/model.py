"""
Core of the BBL totals model.

  Stats      - player / venue / matchup stats "as of" any date (no future leakage)
  features   - per-ball training features
  Baseline   - WASP-style expected-runs table V(balls, wickets)
  BallModel  - LightGBM: probability of 0,1,2,3,4,6,W,X on the next delivery
  simulate   - Monte Carlo of the rest of an innings -> projected total + range
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

CLASSES = ["0", "1", "2", "3", "4", "6", "W", "X"]
CLS_IDX = {c: i for i, c in enumerate(CLASSES)}
RUNS_OF = np.array([0, 1, 2, 3, 4, 6, 0, 1])
OVER_BALLS = 120
MAX_BOWLER_BALLS = 24

FEATS = [
    "innings", "legal_idx", "ball_in_over", "wkts", "runs", "crr", "in_pp", "death",
    "balls_rem", "need", "rrr",
    "s_balls", "s_runs", "part_balls", "bowler_balls_inn", "bat_pos",
    "bat_rpb", "bat_opb", "bat_bdpb", "bat_recent_rpb", "bat_exp",
    "bowl_rpb", "bowl_wpb", "bowl_xpb", "bowl_recent_rpb", "bowl_exp",
    "venue_rpb", "venue_wpb", "mu_diff", "mu_balls",
]


# --------------------------------------------------------------------------- #
# Stats "as of" a date
# --------------------------------------------------------------------------- #
def _cum(df, key, cols, recent=10):
    """Totals strictly BEFORE each row's match (career + last `recent` matches)."""
    df = df.sort_values(["date", "match_id"]).reset_index(drop=True)
    g = df.groupby(key, sort=False)
    for c in cols:
        df["c_" + c] = g[c].cumsum() - df[c]
        df["r_" + c] = g[c].transform(lambda s: s.shift(1).rolling(recent, min_periods=1).sum()).fillna(0)
    return df


class Stats:
    def __init__(self, dels, prior_until=None):
        d = dels.copy()
        d["legal"] = (~(d.is_wide | d.is_nb)).astype(int)
        d["faced"] = (~d.is_wide).astype(int)
        d["bd"] = d.runs_batter.isin([4, 6]).astype(int)
        d["conceded"] = d.runs_total - d.byes
        d["xb"] = (d.is_wide | d.is_nb).astype(int)
        d["bw"] = d.bowler_wicket.astype(int)
        d["w"] = d.is_wicket.astype(int)
        k = ["match_id", "date"]

        bat = d.groupby(["batter"] + k).agg(balls=("faced", "sum"), runs=("runs_batter", "sum"),
                                            bd=("bd", "sum")).reset_index().rename(columns={"batter": "pid"})
        outs = d[d.is_wicket].groupby(["player_out", "match_id"]).size().rename("outs").reset_index() \
            .rename(columns={"player_out": "pid"})
        bat = bat.merge(outs, on=["pid", "match_id"], how="left").fillna({"outs": 0})
        self.bat_cols = ["balls", "runs", "bd", "outs"]

        bowl = d.groupby(["bowler"] + k).agg(balls=("legal", "sum"), conc=("conceded", "sum"),
                                             wk=("bw", "sum"), xb=("xb", "sum")).reset_index() \
            .rename(columns={"bowler": "pid"})
        self.bowl_cols = ["balls", "conc", "wk", "xb"]

        ven = d.groupby(["venue"] + k).agg(balls=("legal", "sum"), runs=("runs_total", "sum"),
                                           wk=("w", "sum")).reset_index()
        self.ven_cols = ["balls", "runs", "wk"]

        mu = d[d.is_wide == False].groupby(["batter", "bowler"] + k).agg(  # noqa: E712
            balls=("faced", "sum"), runs=("runs_batter", "sum")).reset_index()
        self.mu_cols = ["balls", "runs"]

        self.bat = _cum(bat, "pid", self.bat_cols)
        self.bowl = _cum(bowl, "pid", self.bowl_cols)
        self.ven = _cum(ven, "venue", self.ven_cols)
        mu["pair"] = mu.batter + "|" + mu.bowler
        self.mu = _cum(mu, "pair", self.mu_cols)

        if prior_until is not None:  # league-wide priors only from data before the test period
            d = d[d.date < pd.Timestamp(prior_until)]
        L = d.legal.sum()
        self.g = dict(bat_rpb=d.runs_batter.sum() / d.faced.sum(),
                      bat_opb=d.w.sum() / d.faced.sum(),
                      bat_bdpb=d.bd.sum() / d.faced.sum(),
                      bowl_rpb=d.conceded.sum() / L, bowl_wpb=d.bw.sum() / L, bowl_xpb=d.xb.sum() / L,
                      ven_rpb=d.runs_total.sum() / L, ven_wpb=d.w.sum() / L,
                      x_runs=d.loc[d.xb == 1, "runs_total"].mean())

    # ---- shrunk rates from raw totals (used identically in training and prediction)
    def bat_feats(self, b):
        g = self.g
        rpb = (b.c_runs + 60 * g["bat_rpb"]) / (b.c_balls + 60)
        return pd.DataFrame({
            "bat_rpb": rpb,
            "bat_opb": (b.c_outs + 150 * g["bat_opb"]) / (b.c_balls + 150),
            "bat_bdpb": (b.c_bd + 80 * g["bat_bdpb"]) / (b.c_balls + 80),
            "bat_recent_rpb": (b.r_runs + 30 * rpb) / (b.r_balls + 30),
            "bat_exp": np.log1p(b.c_balls),
        }, index=b.index)

    def bowl_feats(self, b):
        g = self.g
        rpb = (b.c_conc + 120 * g["bowl_rpb"]) / (b.c_balls + 120)
        return pd.DataFrame({
            "bowl_rpb": rpb,
            "bowl_wpb": (b.c_wk + 300 * g["bowl_wpb"]) / (b.c_balls + 300),
            "bowl_xpb": (b.c_xb + 300 * g["bowl_xpb"]) / (b.c_balls + 300),
            "bowl_recent_rpb": (b.r_conc + 60 * rpb) / (b.r_balls + 60),
            "bowl_exp": np.log1p(b.c_balls),
        }, index=b.index)

    def ven_feats(self, v):
        g = self.g
        return pd.DataFrame({
            "venue_rpb": (v.c_runs + 1500 * g["ven_rpb"]) / (v.c_balls + 1500),
            "venue_wpb": (v.c_wk + 3000 * g["ven_wpb"]) / (v.c_balls + 3000),
        }, index=v.index)

    @staticmethod
    def mu_feats(m, bat_rpb):
        shr = (m.c_runs + 30 * bat_rpb) / (m.c_balls + 30)
        return pd.DataFrame({"mu_diff": shr - bat_rpb, "mu_balls": m.c_balls}, index=m.index)

    # ---- totals as of a date, for prediction
    @staticmethod
    def _asof(tab, key, cols, date, ids, recent=10):
        sub = tab[(tab.date < date) & tab[key].isin(ids)]
        c = sub.groupby(key)[cols].sum().add_prefix("c_")
        r = sub.groupby(key).tail(recent).groupby(key)[cols].sum().add_prefix("r_")
        out = pd.DataFrame(index=pd.Index(list(ids), name=key)).join(c).join(r).fillna(0)
        return out

    def asof(self, date, batters, bowlers, venue):
        date = pd.Timestamp(date)
        b = self._asof(self.bat, "pid", self.bat_cols, date, batters)
        w = self._asof(self.bowl, "pid", self.bowl_cols, date, bowlers)
        v = self._asof(self.ven, "venue", self.ven_cols, date, [venue])
        pairs = [f"{x}|{y}" for x in batters for y in bowlers]
        m = self._asof(self.mu, "pair", self.mu_cols, date, pairs)
        return b, w, v, m


# --------------------------------------------------------------------------- #
# Training features
# --------------------------------------------------------------------------- #
def clean_matches(matches, dels):
    """Keep full 20-over matches with a normal result (rain-reduced games distort totals)."""
    ok = matches[(matches.overs == 20) & matches.method.isna() & (matches.result != "no result")]
    inn2 = dels[dels.innings == 2].groupby("match_id").target_balls.first()
    bad = set(inn2[inn2 != OVER_BALLS].index)
    return set(ok.match_id) - bad


def add_state(d, lineups):
    d = d.sort_values(["date", "match_id", "innings"], kind="stable").copy()
    d["legal"] = (~(d.is_wide | d.is_nb)).astype(int)
    d["faced"] = (~d.is_wide).astype(int)
    gi = d.groupby(["match_id", "innings"], sort=False)
    d["wkts"] = gi.is_wicket.cumsum() - d.is_wicket
    d["runs"] = gi.runs_total.cumsum() - d.runs_total
    gs = d.groupby(["match_id", "innings", "batter"], sort=False)
    d["s_balls"] = gs.faced.cumsum() - d.faced
    d["s_runs"] = gs.runs_batter.cumsum() - d.runs_batter
    gp = d.groupby(["match_id", "innings", "wkts"], sort=False)
    d["part_balls"] = gp.legal.cumsum() - d.legal
    gb = d.groupby(["match_id", "innings", "bowler"], sort=False)
    d["bowler_balls_inn"] = gb.legal.cumsum() - d.legal
    d["ball_in_over"] = d.legal_idx % 6
    d["crr"] = np.where(d.legal_idx > 0, d.runs * 6 / d.legal_idx.clip(lower=1), 0.0)
    d["death"] = (d.legal_idx >= 96).astype(int)
    d["in_pp"] = d.in_pp.astype(int)
    lim = np.where(d.innings == 2, d.target_balls.fillna(OVER_BALLS), OVER_BALLS)
    d["balls_rem"] = lim - d.legal_idx
    d["need"] = np.where(d.innings == 2, d.target.fillna(0) - d.runs, -1)
    d["rrr"] = np.where(d.innings == 2, d.need * 6 / d.balls_rem.clip(lower=1), -1)
    pos = lineups[["match_id", "player_id", "order"]].rename(columns={"player_id": "batter", "order": "bat_pos"})
    d = d.merge(pos.drop_duplicates(["match_id", "batter"]), on=["match_id", "batter"], how="left")
    d["bat_pos"] = d.bat_pos.fillna(6)
    return d


def build_training(dels, lineups, stats, keep_ids):
    d = add_state(dels[dels.match_id.isin(keep_ids)], lineups)
    b = d[["batter", "match_id"]].merge(stats.bat, left_on=["batter", "match_id"],
                                        right_on=["pid", "match_id"], how="left").fillna(0)
    w = d[["bowler", "match_id"]].merge(stats.bowl, left_on=["bowler", "match_id"],
                                        right_on=["pid", "match_id"], how="left").fillna(0)
    v = d[["venue", "match_id"]].merge(stats.ven, on=["venue", "match_id"], how="left").fillna(0)
    pair = (d.batter + "|" + d.bowler).rename("pair")
    m = pd.concat([pair, d.match_id], axis=1).merge(stats.mu, on=["pair", "match_id"], how="left").fillna(0)
    bf = stats.bat_feats(b)
    X = pd.concat([d.reset_index(drop=True), bf, stats.bowl_feats(w), stats.ven_feats(v),
                   stats.mu_feats(m, bf.bat_rpb)], axis=1)
    X["y_idx"] = X.y.map(CLS_IDX)
    return X


# --------------------------------------------------------------------------- #
# Baseline: WASP-style dynamic programme
# --------------------------------------------------------------------------- #
class Baseline:
    def fit(self, X):
        f = X[X.innings == 1]
        per_ball = f.groupby(["match_id", "legal_idx"]).agg(
            runs=("runs_total", "sum"), wk=("is_wicket", "max"), w=("wkts", "min")).reset_index()
        per_ball = per_ball[per_ball.legal_idx < OVER_BALLS]
        r = np.zeros((OVER_BALLS, 10)); p = np.zeros((OVER_BALLS, 10))
        by_b = per_ball.groupby("legal_idx").agg(r=("runs", "mean"), p=("wk", "mean"))
        cell = per_ball.groupby(["legal_idx", "w"]).agg(r=("runs", "mean"), p=("wk", "mean"), n=("runs", "size"))
        for b in range(OVER_BALLS):
            rb, pb = (by_b.loc[b, "r"], by_b.loc[b, "p"]) if b in by_b.index else (1.3, 0.05)
            for w in range(10):
                if (b, w) in cell.index:
                    c = cell.loc[(b, w)]
                    n = c.n
                    r[b, w] = (n * c.r + 20 * rb) / (n + 20)
                    p[b, w] = (n * c.p + 20 * pb) / (n + 20)
                else:
                    r[b, w], p[b, w] = rb, pb
        V = np.zeros((OVER_BALLS + 1, 11))
        for b in range(OVER_BALLS - 1, -1, -1):
            for w in range(10):
                V[b, w] = r[b, w] + p[b, w] * V[b + 1, w + 1] + (1 - p[b, w]) * V[b + 1, w]
        self.V = V
        return self

    def project(self, runs, balls, wkts):
        return runs + self.V[min(balls, OVER_BALLS), min(wkts, 10)]


# --------------------------------------------------------------------------- #
# Ball model
# --------------------------------------------------------------------------- #
class BallModel:
    def fit(self, X, rounds=400):
        X = X.sort_values("date")
        cut = int(len(X) * 0.85)
        tr, va = X.iloc[:cut], X.iloc[cut:]
        params = dict(objective="multiclass", num_class=len(CLASSES), learning_rate=0.05,
                      num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=2)
        dtr = lgb.Dataset(tr[FEATS], tr.y_idx)
        dva = lgb.Dataset(va[FEATS], va.y_idx)
        self.booster = lgb.train(params, dtr, rounds, valid_sets=[dva],
                                 callbacks=[lgb.early_stopping(30, verbose=False)])
        self.val_logloss = self.booster.best_score["valid_0"]["multi_logloss"]
        return self

    def proba(self, Xarr):
        tl = getattr(self, "_compiled", None)
        if tl is not None:  # C-compiled trees (4x faster), see compile_trees()
            import tl2cgen
            return tl.predict(tl2cgen.DMatrix(np.asarray(Xarr, dtype=np.float64))).reshape(len(Xarr), -1)
        return self.booster.predict(Xarr, num_iteration=self.booster.best_iteration)

    def compile_trees(self, lib_path, nthread=2):
        """Compile the trees to a C shared library (needs gcc) and use it for predictions."""
        import os, tempfile, treelite, tl2cgen
        if not os.path.exists(lib_path):
            txt = os.path.join(tempfile.mkdtemp(), "model.txt")
            self.booster.save_model(txt, num_iteration=self.booster.best_iteration)
            tl2cgen.export_lib(treelite.frontend.load_lightgbm_model(txt), toolchain="gcc",
                               libpath=lib_path, params={"parallel_comp": 8}, verbose=False)
        self._compiled = tl2cgen.Predictor(lib_path, nthread=nthread)
        return self

    def __getstate__(self):
        d = self.__dict__.copy()
        d.pop("_compiled", None)  # compiled library is not picklable
        return d


# --------------------------------------------------------------------------- #
# Monte Carlo simulation of the rest of an innings
# --------------------------------------------------------------------------- #
def simulate(model, stats, ctx, state, n_sims=1000, seed=0, pp_overs=(0, 1, 2, 3, 4, 5)):
    """
    ctx:   date, venue, innings (1/2), batting_order [pids], bowlers [pids], target (inn 2)
    state: runs, legal, wkts, striker, non_striker, batted [pids already in/out],
           s_stats {pid: (balls, runs)}, part_balls, bowler_balls {pid: legal balls},
           current_bowler (or None at an over break), last_bowler
    Returns array of simulated final totals.
    """
    rng = np.random.default_rng(seed)
    order = list(ctx["batting_order"])
    bowlers = list(ctx["bowlers"])
    b, w, v, m = stats.asof(ctx["date"], order, bowlers, ctx["venue"])
    BF = stats.bat_feats(b).loc[order].to_numpy()             # [11, 5]
    WF = stats.bowl_feats(w).loc[bowlers].to_numpy()          # [nb, 5]
    VF = stats.ven_feats(v).iloc[0].to_numpy()                # [2]
    bat_rpb = stats.bat_feats(b).loc[order, "bat_rpb"]
    mu = stats.mu_feats(m, np.repeat(bat_rpb.to_numpy(), len(bowlers)))
    MU = mu.to_numpy().reshape(len(order), len(bowlers), 2)
    # bowler usage weight: recent balls bowled (who actually bowls for this side)
    wt = (w.loc[bowlers, "r_balls"].to_numpy() + 1.0)
    logw = np.log(wt / wt.sum())

    N, nb = n_sims, len(bowlers)
    idx = {p: i for i, p in enumerate(order)}
    bidx = {p: i for i, p in enumerate(bowlers)}
    inn = ctx["innings"]
    target = ctx.get("target") or 0
    limit = OVER_BALLS

    runs = np.full(N, state["runs"], float)
    legal = np.full(N, state["legal"], int)
    wk = np.full(N, state["wkts"], int)
    st = np.full(N, idx[state["striker"]], int)
    ns = np.full(N, idx[state["non_striker"]], int)
    sb = np.zeros((N, len(order))); sr = np.zeros((N, len(order)))
    for p, (bb, rr) in state.get("s_stats", {}).items():
        if p in idx:
            sb[:, idx[p]], sr[:, idx[p]] = bb, rr
    part = np.full(N, state.get("part_balls", 0), int)
    bb_inn = np.zeros((N, nb))
    for p, x in state.get("bowler_balls", {}).items():
        if p in bidx:
            bb_inn[:, bidx[p]] = x
    remaining = [p for p in order if p not in set(state["batted"])]
    queue = np.array([idx[p] for p in remaining] + [-1] * 11)
    qptr = np.zeros(N, int)
    cur = np.full(N, bidx.get(state.get("current_bowler"), -1), int)
    last = np.full(N, bidx.get(state.get("last_bowler"), -1), int)
    alive = np.ones(N, bool)
    x_extra = max(stats.g["x_runs"] - 1, 0)
    rows = np.arange(N)

    def done_mask():
        d = (legal >= limit) | (wk >= 10)
        if inn == 2:
            d |= runs >= target
        return d

    alive &= ~done_mask()
    guard = 0
    while alive.any() and guard < 400:
        guard += 1
        a = np.where(alive)[0]
        # pick a bowler at the start of each over
        need_b = a[cur[a] < 0]
        if len(need_b):
            g = logw[None, :] + rng.gumbel(size=(len(need_b), nb))
            g[bb_inn[need_b] >= MAX_BOWLER_BALLS] = -np.inf
            hl = np.where(last[need_b] >= 0)[0]
            g[hl, last[need_b][hl]] = -np.inf
            allbad = ~np.isfinite(g).any(1)
            g[allbad] = rng.gumbel(size=(allbad.sum(), nb))
            cur[need_b] = g.argmax(1)
        s, bw = st[a], cur[a]
        lg, rn = legal[a], runs[a]
        balls_rem = limit - lg
        need = (target - rn) if inn == 2 else np.full(len(a), -1.0)
        rrr = (need * 6 / np.clip(balls_rem, 1, None)) if inn == 2 else np.full(len(a), -1.0)
        over = lg // 6
        X = np.column_stack([
            np.full(len(a), inn), lg, lg % 6, wk[a], rn, np.where(lg > 0, rn * 6 / np.clip(lg, 1, None), 0),
            np.isin(over, pp_overs).astype(int), (lg >= 96).astype(int),
            balls_rem, need, rrr,
            sb[a, s], sr[a, s], part[a], bb_inn[a, bw], s,
            BF[s], WF[bw], np.tile(VF, (len(a), 1)), MU[s, bw],
        ])
        P = model.proba(X)
        u = rng.random(len(a))
        c = (P.cumsum(1) < u[:, None]).sum(1).clip(max=len(CLASSES) - 1)
        r = RUNS_OF[c].astype(float)
        is_x = c == CLS_IDX["X"]
        is_w = c == CLS_IDX["W"]
        r[is_x] += rng.random(is_x.sum()) < x_extra
        runs[a] += r
        leg = ~is_x
        legal[a] += leg
        sb[a[leg], s[leg]] += 1
        sr[a, s] += np.where(is_w | is_x, 0, r)
        part[a] = np.where(is_w, 0, part[a] + leg)
        bb_inn[a, bw] += leg
        # wicket: next batter in
        aw = a[is_w]
        if len(aw):
            wk[aw] += 1
            nxt = queue[qptr[aw]]
            qptr[aw] += 1
            st[aw] = np.where(nxt >= 0, nxt, st[aw])
        # odd runs swap ends
        odd = (~is_w) & (~is_x) & (r % 2 == 1)
        ao = a[odd]
        st[ao], ns[ao] = ns[ao], st[ao].copy()
        # end of over: swap ends, new bowler
        eo = a[leg & (legal[a] % 6 == 0)]
        st[eo], ns[eo] = ns[eo], st[eo].copy()
        last[eo] = cur[eo]
        cur[eo] = -1
        alive &= ~done_mask()
    return runs


def summarize(totals, runs_now):
    q = np.percentile(totals, [10, 25, 50, 75, 90])
    return dict(mean=float(totals.mean()), p10=float(q[0]), p25=float(q[1]), median=float(q[2]),
                p75=float(q[3]), p90=float(q[4]), remaining=float(totals.mean() - runs_now))
