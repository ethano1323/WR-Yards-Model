# Receiving Yards Projection Model (WR/TE), v3

A static web app (GitHub Pages) plus a free scheduled data job (GitHub Actions). It has two views:
- **Single player:** a full breakdown with every input editable.
- **Slate:** every WR/TE on the week's slate in one sortable table, ranked by EV.

## What's automated vs. manual

| Input | Source | Refresh |
|---|---|---|
| Season and last-4 yards per game, target shares, aDOT, games played (from snap counts) | nflverse | Tue / Thu / Sat / Sun |
| Team dropbacks and pass attempts; team dropbacks in each player's games | nflverse play-by-play | Tue / Thu / Sat / Sun |
| Teammates + injury status (#13), QB options (#7), opponent's starting secondary + injury status (#10) | nflverse rosters, injuries, snap counts | Tue / Thu / Sat / Sun |
| Spread, total, projected attempts (#11), opponent and league Y/A | nflverse + fitted model | Tue / Thu / Sat / Sun |
| Kickoff weather (#8) | Open-Meteo, fetched live in your browser | Each time you load a player or open the slate |
| Line and odds | The Odds API (free key), or "My own line" | Thu / Sat / Sun or manual |
| **Coverage rates, YPRR splits, routes vs. each coverage, total routes, overall YPRR** | **You, from FTN Stats IQ** | Remembered per defense (weekly) and per player |

## Model

```
Efficiency   = defense × defense vs. position × DB injuries × QB × weather
YPG method   = Baseline YPG (season/L4 blend) × TS factor × (proj. attempts ÷ avg) × coverage × efficiency
Route method = Proj. dropbacks × route % × matchup YPRR × TS factor × efficiency          (#5)
                 route % = your total routes ÷ team dropbacks in his games (automated)
                 proj. dropbacks = proj. attempts × team dropbacks/attempts
Mean         = (1 − w) × YPG method + w × route method     (w = 50% default; route method needs total routes)
Coverage     = Σ rate × shrunk split YPRR ÷ overall YPRR                                      (#3)
                 shrunk split = (routes × split + k × overall) ÷ (routes + k)
Defense      = 1 + carry-over × (opp Y/A allowed ÷ league Y/A − 1)    (carry-over fitted by games played)
Def. vs pos. = 1 + 0.28 × (yards allowed to WRs or TEs vs. expected ÷ overall defense ratio − 1)   (only at 10+ defense games; capped ×0.80–×1.20)
Fair line, P(Over) = historical outcome distribution by mean AND player type (aDOT)          (#1, #12)
```

**"Both" coverage view (default):** enter man/zone *and* single/two-high splits.
1. Each view gets its own shrunk coverage effect.
2. The two effects are blended by how unusual this defense is on each, measured in standard deviations (SD): weight ∝ |SD from league avg| + 0.1.
   - Team spread, 2023–25 FTN: man rate 40.2% ± 11.1 points; single-high rate 58.2% ± 7.0 points.
   - The two rates are correlated (r = 0.54), which is why they're blended rather than added.
   - Example: a 60%-man defense with an average shell is weighted 94% man/zone and 6% shell.
3. Once you've entered 16+ defenses for the week, their average becomes the league baseline.
4. Enter one side of each pair and the other fills in (zone = 100 − man). With total routes plus routes vs. one split, the other split's routes fill in too.

**Rates that don't add up to 100%:** FTN doesn't classify every play, so Man + Zone (or 1-Hi + 2-Hi) can total less than 100%. A setting controls what happens:
- **Stretch to 100% (default):** keeps the split. Man 30 + Zone 55 becomes 35.3% / 64.7%.
- **Use as entered:** keeps 30% / 55%; the unclassified 15% counts at his overall YPRR, which slightly softens the coverage effect.

How unusual a defense is (for the "Both" blend) always uses the stretched split, because league averages exclude unclassified plays too. Enter both sides of each pair. A blank side auto-fills as 100 minus the other only in Stretch mode.

**Coverage weighting rule** (applies within each view):
1. If you entered routes for each split, those routes are used.
2. If you only entered total routes (the usual case), routes vs. each coverage = total routes × the league coverage mix. The estimates show in grey (~number) in the routes boxes.
   - The mix is the average of your own entered defenses once 16+ are entered that week; otherwise the 2023–25 FTN average (41% man / 59% zone, 58% single-high / 42% two-high).
   - It uses the league mix, not this week's opponent, because a player's routes so far came against the defenses he has already faced.
3. If you entered no routes at all, the fallback weight (25%) is used.

## What the data says (fits refresh each run; split reliability fitted once)

| Finding | Number | Source |
|---|---|---|
| Routes needed before a split is 50% signal (k) | Man 608 · Zone 773 · Single-high 2,044 · Two-high 2,552 | FTN charting via nflverse, 2023–25, 244 WRs |
| Cover 0–6 splits | Cover 1 ≈ 609, Cover 2 ≈ 645, Cover 4 ≈ 489. Cover 0, 2-Man, 3 and 6 showed **no** detectable signal (treated as overall YPRR) | Same |
| What that means in practice | A WR with 150 routes vs. man gets about 20% weight on his man split | Same |
| Defense Y/A carry-over | 7% (3–5 games) → 20% (6–9) → 27% (10+) | nflverse 2018–25 |
| Defense vs. WR/TE weight | 0% (under 10 games) → 28% (10+) | nflverse 2018–25, 6,105 WR/TE games |
| Missing starting CB / S | Opponent Y/A ×1.012 per CB, ×1.003 per S (small) | 4,252 games, 2018–25 |
| Fair line below mean | about 20% (<45 yds) · 12% (45–70) · 5–12% (70+, depending on player type) | 11,500 WR/TE games |
| Spread vs. pass attempts | About 0 once the game total and team average are known | 3,486 team games |
| Wind (Y/A) | 10–14 mph ×0.97 · 15–19 ×0.94 · 20+ ×0.93 · indoors ×1.02 | 2,646 games |

## Repo layout (must match exactly)

```
index.html
README.md
requirements.txt
data/data.json                      (rebuilt by the workflow)
data/fits_static.json               (coverage-split reliability; keep it)
scripts/build_data.py
scripts/fit_split_reliability.py    (one-time fit; the workflow doesn't run it)
.github/workflows/update-data.yml
```

## Defense vs. WR/TE (Dec 20, 2026 update)

This factor is automatic. The data job measures how many yards each defense has allowed to WRs and to TEs, **compared with what those same players usually get**. That way a defense that has faced several top TEs isn't labeled bad against TEs. It's then divided by the defense's overall pass Y/A ratio, so only the position-specific part is added on top of the existing defense factor.

- **Raw yards allowed misleads:** DET allows 70.9 TE yds/game (league 53.2, +33%), but only +4% vs. what those TEs usually get.
- **When it applies:** only once the defense has 10+ games. Before that, the 2018–25 test found no reliable signal.
- **Weight:** 28% (re-fitted each run). Typical effect is about ±3% for WRs and ±5% for TEs, capped at ×0.80–×1.20.
- **Where to see it:** the Single player "Game context" section has an auto field, "Opp. yards allowed to his position vs. expected", which you can override. The breakdown shows a "Defense vs. his position" row, and the log/CSV has a `posF` column.

## Picks: model + book blend, PLAY / LEAN / PASS (Dec 2026 update)

These changes are based on the Weeks 12–14 log. That log had 165 picks, about 55 a week, and went 52.1% and −1.4% ROI.

| Change | What it does | Default |
|---|---|---|
| **Model vs. book blend** | Fair line used for picks = trust × model fair line + (1 − trust) × book line. P(Over) and EV use this. | 50 / 50 (best predictor of actual yards in the log) |
| **PLAY / LEAN / PASS** | PLAY when EV ≥ Play cutoff; LEAN when ≥ Lean cutoff (info only); otherwise PASS. Slate highlights only Plays. | Play $7.5, Lean $2.5 per $100 (about 9 Plays a week in the log) |
| **Fair-line fit** | The starting estimate for each historical game is this season's average blended with last season (same weights as the app). The fair line's discount (median 79–91% of mean) is real, not noise. | — |
| **Returning-teammate trim** | Only for teammates with 10%+ target share who missed his team's **last** game; total trim capped at −10% | — |
| **Route-method weight** | 50% → 25% (existing users are migrated once) | 25% |
| **DNP / void** | "DNP" button on each log row: the bet counts as void and drops out of every stat | — |
| **Disagreement warning** | Reworded to "Big disagreement with the book: double-check". In the log, big disagreements weren't worse picks. | 20% |

The log now shows PLAY and LEAN records separately, plus **"Results over the book line."** That figure should sit near 50%; far above means lines have been running low (a hot stretch, like Weeks 12–14 at 60.6%).

Caution: the defaults were chosen on the same 165 picks, so expect real results to be lower than the backtest. Re-check after 3–4 more weeks of logging.

## Small samples & last season

- **Small samples lean on last season.** Season YPG = (games × this season + k × last season) ÷ (games + k). Target share works the same way.
  - k is fitted on 2018–25 WR/TE games and refit every run: YPG 5.0 games (2.5 if he changed teams), target share 2.0 (1.5).
  - This cut next-game error by about 12% vs. this season alone.
- **Week 1, or a player who hasn't played yet:** last season only. Players on a current roster with no games this season are added from last season.
- **Last-4 weight:** scales down when he has fewer than 4 games.
- **aDOT:** blended with last season, which counts as 20 targets.
- **Returning teammates:** when a meaningful teammate (10%+ target share) who missed recent games plays again, the player's projected share is trimmed. It's the reverse of redistributing an out player's targets.

## Adding / hiding players

- **Add a player** (Slate tab): type any WR/TE. Added players always show, regardless of the yards filter, missing lines or injury status. An injured player you add is marked as playing this week.
- **"He's playing" button** (Single player view): appears when the data lists a player as IR/Out/Doubtful. Click it once he's activated. It lasts for the week.
- **Hide** button on each slate row: removes him until you click ↺ in "Hidden players".

## Cross-device sync

- **What syncs:** FTN entries, game context, added/hidden players, settings and the log. They're stored in a secret gist on your own GitHub account.
- **Setup:** paste the same fine-grained token (only "Gists: Read and write") on each device.
- **Merging:** changes upload about 3 seconds after you make them, and download when you open or return to the page. FTN entries and the log merge item by item, so edits on two devices don't erase each other.

## Injury handling

- **Statuses treated as out:** **IR** (all reserve lists: IR, PUP, NFI, suspended), **Released**, **Out** and **Doubtful**.
  - IR and released come from the nflverse roster, because IR players never appear on the weekly injury report.
  - Out and Doubtful come from the injury report.
  - **Questionable** is shown with a badge but left unchecked for you to decide.
- **Hidden by default** from the player picker and the slate. Tick "Also show IR / Out / Doubtful players" to see them.
- **Pre-checked as OUT** in teammates, the opponent's secondary, and the QB choice.
- **No double counting:** only the part of an out player's targets that teammates' stats don't already reflect is redistributed.
  - Formula: redistributed = share × (1 − [season weight × games missed ÷ team games + recent weight × last-4 games missed ÷ 4]).
  - Example: with Puka Nacua, Davante Adams and Terrance Ferguson on IR, Tyler Higbee goes from 11.7% to 18.1%, not 35.8%.

## Slate tab tools

| Tool | Where | What it does |
|---|---|---|
| **Team filter** | "Teams to show" chips | Click any teams (e.g. GB, LA, KC, BUF) to show only their players, the defenses they face, and their games. "Show all teams" clears it. |
| **Defense coverage rates** | Defense table | One row per defense facing your selected teams |
| **Game context** | One panel per game | Total, spread, indoors, wind, rain/snow; per team: starting QB, projected pass attempts, pass catchers OUT, secondary OUT. Pre-filled from the injury report, expected starter and forecast. "Reset this game to automatic" undoes your edits. |
| **Adjust** (per player) | Button on each row | Override season or last-4 yards/game, aDOT, projected target share, and the sportsbook used |
| **Open** (per player) | Button on each row | Full single-player breakdown |

**Shared context:** injuries, QB, total/spread, weather and pass attempts are stored per team or game for the week, so both views always agree. Marking a receiver out on the slate also shows him out when you open a teammate in Single player view, and the reverse.

## Settings (top of page, apply to both views)

| Setting | Plain meaning | Default |
|---|---|---|
| Full season vs. recent games | How much the last 4 games count vs. the whole season | 60% season / 40% recent |
| Mix of the two projection methods | Routes-based vs. per-game-based (routes-based needs total routes) | 25 / 75 |
| How much to trust the model vs. the book line | Mix used for the fair line, P(Over) and EV | 50 / 50 |
| PLAY / LEAN cutoffs | Minimum EV ($ per $100) to call a pick a Play or a Lean | 7.5 / 2.5 |
| How much to trust coverage splits | Recommended = what 2023–25 data supports | Recommended |
| If you enter splits but no route counts | How much the splits count when the model can't size them | 25% |
| Ask me to double-check when the model and book disagree by more than | Triggers the ⚠ double-check note (not a reason to pass) | 20% |
| Rain/snow penalty | Yards cut when "Heavy rain/snow" is checked | 5% |

## Weekly workflow

1. **Thursday onward:** check the top bar on the site for the current week and the props timestamp. On the Slate tab, click the teams you care about.
2. **Slate tab, enter coverage once per defense:** fill in man % and single-high % for each defense in "Defense coverage rates" (the other side of each pair auto-fills).
3. **Enter each player's FTN data in his row:** overall YPRR, his Man/Zone/1-Hi/2-Hi YPRR, total routes, and routes vs. Man and vs. 1-Hi (the other routes auto-fill).
4. **Sort by EV/$100.** Blue rows are +EV with complete FTN data. ⚠ marks an edge flagged as unusually large.
5. **Check Game context** for each game: injuries (Out/Doubtful pre-checked; decide on Questionable), QB, weather. Use **Adjust** for player-level tweaks.
6. **Save the bets:** click **Save +EV bets to log** on the slate, or **Save to log** on a single player.
7. **After the games:** enter actual yards in the log.

## Troubleshooting

| Problem | Fix |
|---|---|
| No "Update model data" in the Actions tab | The workflow must be at exactly `.github/workflows/update-data.yml` at the top level. Create it with **Add file → Create new file**. |
| Fails at **Check repo layout** | The red message names the missing file. Upload it at the path shown in the repo layout above. |
| Fails at **Install dependencies** | Re-upload `requirements.txt` from the zip. |
| Fails at **Build data/data.json** | Copy the last red lines from the step log. Usually it's a temporary download error, so re-run once. |
| Fails at **Commit updated data** (403) | Go to **Settings → Actions → General → Workflow permissions → Read and write permissions**. |
| "No data file found: manual mode" | Run the workflow, then hard-refresh. |
| Slate shows 0 players | Untick "Only players with a line" (props may not be posted yet) or lower "Min season YPG". |
| A player is missing | His team may have already played this week (the slate only lists upcoming games), or he's filtered out. Use "Add a player" on the Slate tab. |
| Sync says 401 / 403 / 404 | The token is wrong, expired, or lacks **Gists: Read and write**. Make a new one and reconnect. |
| Props stopped late in the month | The credit reserve was reached. Use "My own line" until credits reset on the 1st. |

Data: nflverse (CC-BY 4.0; FTN charting data via nflverse, CC-BY-SA 4.0), The Odds API, Open-Meteo (CC-BY 4.0).
