# Antioquia Land Release Digital Twin: local viewer (`app/`)

## What this application is and is not

A small, local, **read-only** Streamlit application for the repository `ai-systems-synthesis-project`. It lets a reader
inspect the simulated 52-week season of humanitarian land release in 15 municipalities of Antioquia, Colombia, the way
the people in the programme would.

- **It is** a viewer of a **simulated** season, built on the frozen `twin/` package and the saved outputs in `runs/`
  and `models/`.
- **It is not** for field or operational use. The repository's notebook (`integrated_system.ipynb`) and reflective
  synthesis paper (`module_summary.pdf`) are the graded work and are complete on their own. The paper's supplement
  (`module_summary_supplement.pdf`) and the two-fixes test (`experiments/`) support the paper. This application is a
  disclosed extra.

## Screens

Screens marked *restricted* carry the heading "Inside the twin (restricted)".

- **🧭 Guided Tour** (*restricted*, opens first): ten stops, from the season's map to its evaluation and the public
  summary (naming one zone, `SAB-Z02`, and two areas, `SAB-0246` and `SAB-0214`, with no Evaluation results shown).
  Draws immediately and loads the saved season at the bottom of the page so every stop opens at once.
- **Command & Planning Overview** (*restricted*): the season at a chosen week (zones declared free, areas released,
  sign-offs, plans), an interactive map of the twin's cell grid (defaulting to the risk model's chance in force in
  the selected week and distinguishing unflagged areas in surveyed zones from unsurveyed zones), the risk model's
  chance of mines beside each week's land release status, the contamination categories, the real-world grounding,
  the municipality explorer, the planning dashboard and the season's progress.
- **Land Release & Clearance Pipeline** (*restricted*): each area's path through the twin's process, from the desk
  study to the decision, with its log entries, reviews and sign-off sheet.
- **Literature, Standards & Governance Library**: the project's references, standards, datasets, model cards,
  datasheets and risk register.
- **1. Weekly Operations** (*restricted*): segmented views for the plan in force, task orders, team reports, decisions
  on areas and zones with who decided and the rule check, "insufficient evidence" notices, team attrition, the
  season's end, and the regional & municipality map explorer.
- **2. Plan & Completion Forecast** (*restricted*): segmented views for the visual planning dashboard, the week-1
  integer programme beside the rule of thumb, monthly plan evolution, the risk overlay's monthly learning, the
  completion forecast (P10, P50, P90; it assumes its plan holds), and the regional planning map.
- **3. Operational Log** (*restricted*): segmented views for the story of any zone, a ledger of decisions
  by the four roles (`twin.season.ROLES`) and the tools they cited (in the saved run, a stated sign-off policy stands
  in for each role), and a searchable full log table.
- **4. Dossier Sign-Off Reviews** (*restricted*): segmented views for the dossier reviews and sign-off sheets (headed
  "Recommendation only: a person decides"), the rule check's results (R1–R6) and safeguards, and the full reviews table.
- **5. Weekly Situation Reports** (*restricted*): each week's draft, the facts it was given and the figure check.
- **6. Public Summary**: segmented views for `twin.municipal_summary()` only (overview board, municipal fact-sheet
  cards, and summary table); no zone, area or team named; victims as municipal counts.
- **7. Evaluation (Hidden Truth)**: segmented views starting with the five goals summary table (paper, Table 1),
  then the 20-seed replay, forecast coverage, critical failures, injected scenarios, the 140-season two-fixes test
  (`runs/experiments/` and supplement S8), the agent against the coded rules, seed-0 field truth, expected vs. actual
  mine areas by municipality, the domain-expert audit, and the notebook's figures (including
  `architecture_paper.png`) and documentation, under "The simulation's hidden truth, for evaluation only".
- **8. About & Data Rules**: what the application is, the data rules, how it was made, the run it shows, and a scan
  of its own code.

## What it looks like

Seven pictures of the application, for a reader who doesn't run it. The season in them is simulated; the victim counts
are real, from Colombia's open data. Pictures marked *restricted* come from screens headed "Inside the twin
(restricted)", which in real use would stay inside the programme.

**The map at week 30** (*restricted*, Command & Planning Overview). The darker a cell, the higher the risk model's chance
of mines: where to look first, not evidence about an area. The blue and green cells have been released.

![Map of the 15 municipalities at week 30, shaded by the risk model's chance of mines, with released areas on top](pictures/1_map_week_30.png)

**The first plan** (*restricted*, Screen 2). Fourteen zones across and the season's months down, as worked out in week 1.
A new plan follows each month.

![The first plan: fourteen zones by month, with survey, clearance or both](pictures/2_first_plan.png)

**A sign-off sheet** (*restricted*, Screen 4). Area `SAB-0246` in week 30: the whole sheet, and its end enlarged. The
decision is left for a person.

![A whole sign-off sheet beside its rule check and its empty decision and signature lines](pictures/3_signoff_sheet.png)

**The figure check on a weekly report** (*restricted*, Screen 5). Week 20: six of the report's nine sentences, and the
facts they were checked against.

![Six sentences with every number highlighted in green, beside the week's facts](pictures/4_weekly_report.png)

**The public fact sheets** (Screen 6). Two of the 15 municipalities at the season's end, with no zone, area, team or
coordinate.

![Public fact sheets for El Carmen de Viboral and Granada, with counts by municipality only](pictures/5_public_fact_sheets.png)

**The funding shock** (Screen 7, for evaluation only). Three of the four clearance teams and two of the four survey teams
stand down for three months from week 14. On average over the same 20 seasons, 2.3 fewer mine areas are cleared and 1.7
fewer zones are declared free.

![Mine areas cleared and zones declared free, week by week, with and without the funding shock](pictures/6_funding_shock.png)

**The expert review** (Screen 7, for evaluation only). Travis's verdicts on 14 of the agent's reviews and six of its
weekly reports.

![Twelve of 14 reviews judged acceptable, two flagged as errors, and six of six weekly reports judged accurate](pictures/7_expert_review.png)

## How to run it

From the repository's root in PowerShell, with Python 3.13:

```powershell
python -m venv app\.venv
.\app\.venv\Scripts\Activate.ps1
pip install -r app\requirements.txt
cd app
streamlit run app.py
```

Run `streamlit run app.py` from inside `app/` so that `app/.streamlit/config.toml` (`address = "localhost"`,
`gatherUsageStats = false`) applies. The first screen, the guided tour, opens at once and rebuilds the season from the
saved reviews and reports while you read it (`client=None`, no key), which takes about two minutes the first time;
after that, screens open at once.

To run the read-only automated viewer check suite (syntax, self-check scans, map/timeline invariants, and screen
rendering across navigation views) from the repository's root:

```powershell
.\app\.venv\Scripts\python.exe app\tests\test_viewer.py
```

## Data, safety and privacy rules

1. **Write only inside `app/`.** Nothing outside `app/` is changed.
2. **Read-only.** The application never writes to `runs/`, `models/`, `figures/` or `data/`, never calls a language
   model, never reads an API key, and never calls `evaluate.replay` or `evaluate.run_case`. If `models/gate.csv` or
   `runs/reviews/` is missing, it stops with a message and never fits the risk models.
3. **No coordinates.** The application never reads `data/` itself; it uses the twin's own loaders, which set the
   coordinates aside. No map has axes, scale or coordinates.
4. **Victims only as counts by municipality.**
5. **Restricted layers stay inside the twin.** Operational zones, hazardous areas, field teams, community consultation
   and the access feed appear only on screens headed "Inside the twin (restricted)". Tables exported from restricted
   screens are named `RESTRICTED_…`.
6. **The hidden truth stays on the Evaluation screen**: the simulation's truth labels, the `mined` and `reference`
   columns of `runs/season_reviews.csv`, `result.mined`, `result.base_mined`, `result.metrics`, `runs/replay/`,
   `runs/experiments/` and `runs/expert_review.csv`.
7. **Business level.** No technical data on munitions and no new text about explosive items; saved texts are shown as
   they are. The contamination categories are the national demining register's own (MAP, MUSE, AEI), with no device
   models, mechanisms or calibres.
8. **Local and private.** It runs on `localhost`, offline, with usage statistics off and no outside fonts, scripts or
   network calls.

## How it was made

- **The `twin/` package, rules, prompts and `integrated_system.ipynb`:** written by **Claude (Anthropic)** under
  **Travis's** direction. **The paper, `module_summary.pdf`:** drafted by **Claude** to a design Travis approved,
  and reviewed by him. Both as the repository's root `README.md` discloses.
- **This application (`app/`):** built by **Travis** with **Google Antigravity**, reading the frozen `twin/` package
  and the saved season outputs. **Reviewed and corrected by Claude (Anthropic)** at Travis's request. On 31
  October 2026, Claude rebuilt the contamination categories on the national register, took the week-by-week states
  from the twin's own records, corrected labels and counts, and checked the application's statements against the
  twin and its sources. On 18 November 2026, Claude reviewed Travis's later changes with Antigravity (12 and 18
  November: navigation and layout, the map's week-by-week chances, the ledger of decisions by role, the paper's
  sources and the test suite) and corrected the ledger's count of decisions that cite a tool, its wording on who
  signs off, one attribution in the library, and this note. On 23 December 2026, Claude brought the library screen's
  wording into line with the revised paper and risk register, and added a test that keeps them in step. On 25
  December 2026, Claude reviewed Travis's latest changes with Antigravity (the two-fixes results, and one view at a
  time on Screens 3, 4 and 6) and wrote the brief from which Travis and Antigravity corrected them and added the five
  goals, the comparison by municipality and the guided tour; Claude then checked the result and corrected the tour's
  wording and one label in the library. On 26 December 2026, Claude added the pictures in this file, taken
  from the running application.
