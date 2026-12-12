"""
Private web app for the BBL totals model.

Run locally:   APP_PASSWORD=secret uvicorn app.main:app --port 8000
Environment:   APP_PASSWORD (required in production), BUNDLE_PATH, COMPILED_LIB, SIMS
"""
import os
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # model.py must be importable as "model" for the pickled bundle

from fastapi import Depends, FastAPI, HTTPException, status  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.security import HTTPBasic, HTTPBasicCredentials  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from predict import load_bundle, name_index, project  # noqa: E402

BUNDLE_PATH = os.environ.get("BUNDLE_PATH", str(ROOT / "artifacts" / "bundle.joblib"))
COMPILED_LIB = os.environ.get("COMPILED_LIB", str(ROOT / "artifacts" / "trees.so"))
SIMS = int(os.environ.get("SIMS", "1000"))
PASSWORD = os.environ.get("APP_PASSWORD", "")

B = load_bundle(BUNDLE_PATH)
try:
    B["model"].compile_trees(COMPILED_LIB, nthread=int(os.environ.get("THREADS", "1")))
except Exception as e:  # falls back to plain LightGBM if the C toolchain is missing
    print(f"Compiled trees unavailable, using LightGBM ({e})")
NAMES = name_index(B)

_m = B["matches"].sort_values("date")
_bbl = _m[_m.event.str.contains("Big Bash", na=False)]
TEAMS = sorted(_bbl[_bbl.season.isin(_bbl.season.unique()[-3:])][["team1", "team2"]].stack().unique())
_venue_counts = _bbl.venue.value_counts()
VENUES = list(_venue_counts.index) + sorted(set(_m.venue) - set(_venue_counts.index))
PLAYERS = sorted(set(B["lineups"].player))

app = FastAPI(title="BBL Totals Model", docs_url=None, redoc_url=None)
security = HTTPBasic()


def auth(cred: HTTPBasicCredentials = Depends(security)):
    if not PASSWORD:
        raise HTTPException(503, "Set the APP_PASSWORD environment variable to use this app")
    if not secrets.compare_digest(cred.password.encode(), PASSWORD.encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Wrong password",
                            headers={"WWW-Authenticate": "Basic"})


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/", dependencies=[Depends(auth)])
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.get("/api/meta", dependencies=[Depends(auth)])
def meta():
    return {"teams": TEAMS, "venues": VENUES, "players": PLAYERS,
            "data_until": str(_m.date.max().date())}


@app.get("/api/lineup", dependencies=[Depends(auth)])
def lineup(team: str):
    """Most recent playing XI for a team, in batting order."""
    lu = B["lineups"].merge(_m[["match_id", "date", "venue"]], on="match_id")
    lu = lu[lu.team == team]
    if lu.empty:
        raise HTTPException(404, f"No line-ups for {team}")
    last = lu[lu.date == lu.date.max()].sort_values("order")
    return {"team": team, "date": str(last.date.iloc[0].date()), "players": list(last.player)}


class MatchState(BaseModel):
    date: str
    venue: str
    innings: int = 1
    target: int | None = None
    batting_order: list[str]
    bowling_xi: list[str]
    score: int = 0
    wickets: int = 0
    overs: str = "0.0"
    striker: str
    non_striker: str
    out: list[str] = []
    batter_stats: dict[str, list[int]] = {}
    bowler_balls: dict[str, int] = {}
    current_bowler: str | None = None
    last_bowler: str | None = None


@app.post("/api/predict", dependencies=[Depends(auth)])
def predict(s: MatchState):
    S = s.model_dump()
    if len(S["batting_order"]) < 2 or len(S["bowling_xi"]) < 5:
        raise HTTPException(422, "Need the batting order (11 names) and the bowling XI")
    for p in (S["striker"], S["non_striker"]):
        if p not in S["batting_order"]:
            raise HTTPException(422, f"{p} is not in the batting order")
    return project(B, S, sims=SIMS, names=NAMES)
