# BBL Innings Total Model

Per-ball LightGBM model + Monte Carlo simulation, with a WASP-style baseline to beat.
Player names must match Cricsheet spelling (e.g. "GJ Maxwell"), as in your people.csv.

## Setup
    pip install -r requirements.txt

## 1. Parse your Cricsheet JSON files
    python parse_cricsheet.py path/to/bbl_json path/to/t20i_json --out processed

## 2. Train + backtest on the latest season (prints the report, saves model_bundle.pkl)
    python train_and_backtest.py --data processed
    # or choose a season: --test-season 2024/25   (faster check: --max-test-matches 15)

Read the report like this:
- model_MAE lower than baseline_MAE  -> the player/venue layer is adding value
- range_hit_rate near 0.80           -> the 80% ranges are honest

## 3. Live projection (pre-match or after every wicket)
Copy match_state_example.json, fill in the real teams and current score, then:
    python predict.py my_match.json

## How it works
1. Stats: player, bowler, venue and batter-vs-bowler records as of the match date only
   (no future data), shrunk toward league average when the sample is small.
2. Ball model: probability of 0/1/2/3/4/6/wicket/extra for the next ball given the striker,
   bowler, venue, phase, score, wickets and chase situation.
3. Simulation: plays out the rest of the innings 2,000 times (choosing bowlers within
   their 4-over quotas, bringing in the next batter on each wicket) -> projected total + range.
4. Baseline: expected runs from balls + wickets alone, V(b,w). The model must beat it.

## 4. Private web app (deployed on Render)
Run locally:
    pip install -r requirements.txt
    set APP_PASSWORD=yourpassword        (Windows; use export on Mac/Linux)
    uvicorn app.main:app --port 8000
Open http://localhost:8000 (any username, your password).

Deploy on Render:
1. Push this folder to a private GitHub repo.
2. Render dashboard -> New -> Blueprint -> pick the repo (it reads render.yaml).
3. Enter APP_PASSWORD when asked. First build takes ~5 minutes.
4. Free plan sleeps after 15 min idle (first request then takes ~1 min) and is slow
   (~0.1 CPU). Starter plan ($7/mo) is always on and ~5x faster.

Updating the model after new matches:
    python parse_cricsheet.py bbl_json t20s_json --out processed
    python train_and_backtest.py --data processed
    python -c "import pickle,joblib; joblib.dump(pickle.load(open('model_bundle.pkl','rb')),'artifacts/bundle.joblib',compress=3)"
then commit and push artifacts/bundle.joblib - Render redeploys automatically.
