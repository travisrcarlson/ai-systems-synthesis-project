# A Digital Twin That Plans and Runs Land Release in Antioquia, Colombia

A digital twin of land release in the 15 Antioquia municipalities of the RELand study, which helps people plan a season of survey and clearance and run it week by week. One state model of the pilot (municipality, operational zone, area and task, with the teams and the calendar) is kept in step with the teams' reports. The twin changes what the teams do, and the status of land, only through decisions a person approves, and it records every report and every decision in one log. Overlays read the twin and recommend: data layers, each registered with its source, licence and sensitivity, and six decision tools across machine learning, optimisation, statistics, generative AI and agentic AI, each of which can answer "insufficient evidence". A season replay against a simulated field, 20 seeds for each policy, measures how the system behaves, and five injected scenarios test it when things go wrong. The six earlier projects of my AI capstone on humanitarian mine action appear as insights. This is the seventh project.

> **Status (25 December 2026):** complete and ready to submit: built, reviewed, smoke-tested and run in full on my computer with my OpenAI API key; I have judged a sample of the agent's reviews and of the model's situation reports (`runs/expert_review.csv`); sections 11 and 12 of the notebook, the model cards and the risk register written from the results; the application in `app/` built and checked; the paper, `module_summary.pdf`, written and reviewed against the brief and the rubric, then revised with its supplement, `module_summary_supplement.pdf` (18 and 30 November), and again on 23 December, with two of the fixes it names tested in the season replay (`experiments/`) and the 2026 editions of its two reports on mine action.

## The earlier projects in this one
All six earlier projects of the capstone contribute as insights (notebook, section 2.4); none is reused as code, and the datasets of P1, P2 and P3 are reused as data layers.

| Project | Udacity title | Insight | Where it shows here |
|---|---|---|---|
| P1 | AI Programming Foundations Project | Check data as it arrives | the data layers' loaders; the report checker |
| P2 | Conduct a Statistical Analysis Using Python | Show uncertainty as intervals, and watch change over time | the completion forecaster; the season replay's ranges; the risk overlay's learning in the season |
| P3 | Applied Machine Learning: Model Design, Training, and Performance Evaluation | A simple baseline first, tested on held-out municipalities | the risk overlay's gate; the planner against a rule of thumb |
| P4 | Deep Learning Systems | A model should answer "unknown" when it is unsure | every overlay can answer "insufficient evidence" |
| P5 | Generative AI Applications | Synthetic data serve stress tests, never proof of field performance; generated output is checked before use | the simulated field and the scenarios; the situation report's figure check |
| P6 | Design of Autonomous and Semi-Autonomous Agentic Workflows | An evidence register, a coded veto and a person's sign-off | the dossier reviewer and its rule check; the one log as the only write-back |

## What's in this repository
- `module_summary.pdf`: the reflective synthesis paper (APA 7), in its seven sections: Overview and Industry Context; Integration Rationale; System Design and Technical Decisions; Ethical Considerations and Responsible AI; Evaluation and Reflection; Professional Relevance; References.
- `module_summary_supplement.pdf`: the paper's supplement, with what its word limit leaves out: the rule check and the national criteria, every policy's results over the 20 seeds, the paired comparisons, the forecasts' coverage, the injected scenarios, the agent's season and my expert review, the failure cases, limits and a future experiment, and two of the fixes they point to, tested.
- `integrated_system.ipynb`: the notebook, in 12 sections: the industry context, problem, users and boundaries; the architecture; setup; the data and data layers; the twin; planning; operations; release (the dossier reviewer, the rule check and sign-off); the season replay and its evaluation; the injected scenarios; failure cases, limitations and governance; and the summary. Sections 11 and 12 are written from the full run's results.
- `twin/`: the package that holds every component; the notebook calls it and shows its outputs.

  | Module | What it holds |
  |---|---|
  | `config.py` | the pilot, the national criteria, the season's settings and the simulation's assumptions, each marked as my setting or the project's |
  | `data.py` | loading and checking the three datasets |
  | `core.py` | the twin: the state model, the calendar, reports, decisions, the one log and the read-only view |
  | `layers.py` | the layer registry, and the twin built from it |
  | `overlays.py` | the overlay contract: a recommendation with its evidence, uncertainty and limits, or "insufficient evidence" |
  | `prioritise.py` | risk prioritisation: the baseline-first gate on ranking and calibration, and learning in the season |
  | `factors.py` | the planning factors, from simulated flagged areas |
  | `planner.py` | the season planner: the integer programme and the rule of thumb |
  | `forecast.py` | the completion forecaster (Monte Carlo) |
  | `checker.py` | the report checker: coded checks and an isolation forest |
  | `agent.py`, `review.py`, `rules.py` | the dossier reviewer agent with its tools and safeguards; the reviewers; the rule check |
  | `sitrep.py` | the weekly situation report and its figure check |
  | `season.py` | the monthly and weekly loops of a season, and the season's measures |
  | `field.py` | the simulated field, which stands in for the teams; with the risk models' fit before the season (each municipality's chances from the other 14 municipalities' labels) and the evaluation, the only code that reads RELand's labels |
  | `scenarios.py` | the five injected scenarios |
  | `evaluate.py` | the season replay: the policies, the seeds, the parallel runs and the saved records |
  | `standins.py` | the stand-in models that test the agent's code path without a key |

- `rules/land_release_rules.md`: the rules the agent looks up, paraphrased from IMAS 07.11, 08.10 and 08.20 with their section numbers, and the project's own rules, marked as such.
- `prompts/system_prompt.md` (the dossier reviewer) and `prompts/sitrep_prompt.md` (the situation report).
- `data/`: three public datasets, copied unchanged from P1, P2 and P3, with sources, licences and checksums in `data/README.md`; `docs/datasheets/` has a datasheet for each.
- `docs/model_cards/`: a model card for each model (the risk model, the report checker, the dossier reviewer agent and the situation report), and `docs/risk_register.md`, the risk register, by the NIST AI Risk Management Framework's four functions.
- `figures/`: the notebook's figures, saved when it runs; and `architecture_paper.png`, the paper's Figure 1: the notebook's architecture diagram with larger type, drawn by `docs/architecture_figure.py`.
- `app/`: an extra beside the notebook: a local, read-only Streamlit viewer of the agent's season. It opens with a guided tour of ten stops, and shows the operations, the plans and forecasts, the log, the dossier reviews and sign-off sheets, the situation reports, the public summary and, kept apart, the evaluation: the paper's five goals, the mine areas expected and held in each municipality, the injected scenarios, my expert review and the two fixes. It is built on the frozen `twin/` package and the saved runs; it writes nothing, calls no model and reads no key. Its own `README.md` has its screens and data rules.
- `models/`: the risk models' scores, the gate's table and the calibration, fitted by the first run and saved so that later runs give the same results.
- `runs/`: saved by the full run: the agent's reviews (`runs/reviews/`, a trace, a result and a sign-off sheet for each), the situation reports (`runs/sitreps/`), the season replay's records (`runs/replay/`), and the agent's season's reviews, log and run information. `runs/expert_review.csv` holds my expert review: the 2 reviews that differ from the coded rules, and a sample drawn at random with a fixed seed, 12 of the 94 that match them (4 of each outcome) and 6 of the 52 situation reports; for each, the question I was asked and its options, my answer word for word, and Claude's notes, checked against the saved files.
- `experiments/`: two of the fixes the paper names, tested in the season replay beside the frozen `twin/` package: stricter rules for cancelling land, and a correction for the forecast's P90 weeks. Its own `README.md` has the settings, the measures and the rules for calling either an improvement, written down before any result, and what came out. The 140 seasons and the tables are in `runs/experiments/`; the supplement's section S8 reports them.
- `requirements.txt`: the Python environment, from `pip freeze`.

## How to run
Needs Python 3.13.0 and Git. The saved seasons are read back only on that release; on another release of Python 3.13 the notebook runs all 200 again (about 40 minutes with two worker processes).

```
git clone https://github.com/travisrcarlson/ai-systems-synthesis-project.git
cd ai-systems-synthesis-project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook integrated_system.ipynb
```

On macOS or Linux, activate with `source .venv/bin/activate`. If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. In Jupyter, choose **Kernel > Restart Kernel and Run All Cells**, or run the whole notebook from the terminal:

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 integrated_system.ipynb
```

**From this repository as committed**, the notebook reads the fitted models in `models/` and the saved runs in `runs/` back instead of computing them again, as long as the code, the rules, the prompts, the data and the versions of Python and the libraries are unchanged; in this project's tests, a fresh clone ran the notebook from start to end without a key and without errors.

**The first run** (with `models/` and `runs/replay/` empty) fits the risk models and their gate and saves them in `models/` (about 3 minutes on two processors in this project's tests; a refit there gave identical files, while on another computer the last digits can differ, which is why the fit is saved), and runs the season replay: 200 seasons (5 policies and 5 scenarios, 20 field seeds each) in parallel worker processes, one fewer than the computer's processors and at most 8 (about 40 minutes with two worker processes in this project's tests). Each season is saved in `runs/replay/` as soon as it finishes, so a stopped run resumes where it stopped, and a later run reads the seasons back unless the code, the rules, the prompts, the fitted models, the data or the versions of Python or the libraries have changed. To choose the number of worker processes, set the environment variable `N_JOBS` before starting (PowerShell: `$env:N_JOBS = "4"`); `1` runs the seasons one after another.

**Without an API key**, the notebook runs everything except the model's calls: the agent's tools and safeguards are tested with a scripted stand-in model (section 8), and section 9.2 reads the agent's saved reviews from `runs/`; before the full run there are none, and section 9.2 says so.

**With an OpenAI API key**, set it as an environment variable named `OPENAI_API_KEY` before starting Jupyter (PowerShell, for one window: `$env:OPENAI_API_KEY = "..."`). Never put the key in the notebook or the repository: the notebook only checks whether it is set, and never prints or saves it. Section 9.2 then runs the agent on every dossier of seed 0's season (about 100 reviews), and the model drafts each week's situation report (52); both are saved in `runs/`. A saved review or report with the same inputs is reused, so a stopped run resumes where it stopped; to run the agent again from the start, delete `runs/reviews/`. Section 9.2 reports the run's time and cost.

**The smoke test.** To try it first, set the environment variable `SMOKE_TEST` to `1` before starting (PowerShell: `$env:SMOKE_TEST = "1"`). The agent then makes 5 reviews and the model drafts 2 reports, the coded rules and the coded draft take over after that, and the season replay runs on 2 seeds instead of 20; everything is saved in `runs_smoke/`, which is not committed. Without a key, the whole smoke test took about 10 minutes on two processors in this project's tests, including the models' fit; with a key, on my computer with 8 worker processes, about 20 minutes, and the model's calls cost about 1.5 US cents.

**The two fixes' test** (optional; its seasons are saved) needs no key: `python experiments/summarise.py` makes its tables again from the saved seasons in seconds, and `python experiments/two_fixes.py` runs any of the 140 seasons that are missing or were made by other code or other versions of Python or the libraries (with two worker processes, about 35 minutes for all of them in Claude's workspace and about an hour on my computer).

**The application** (optional; the notebook is complete without it) has its own environment. From the repository's root in PowerShell:

```
python -m venv app\.venv
.\app\.venv\Scripts\Activate.ps1
pip install -r app\requirements.txt
cd app
streamlit run app.py
```

It opens on `localhost` with a guided tour of ten stops, and rebuilds the agent's season from the saved reviews and reports while you read it, which takes about two minutes the first time.

## How this project is made
I chose the use case, the country and the pilot, the digital-twin design (a digital shadow with approved write-back, for planning and operations), and every setting of the simulation that the notebook marks as mine, one question at a time; I approved the design. Claude (Anthropic) researched the sources, wrote the `twin/` package, the rules, the prompts and the notebook, and tested them in its workspace with scripted stand-in models, without a key. I run the smoke test and the full run on my own computer with my OpenAI API key, judge a sample of the agent's reviews and of the model's situation reports, and review every change before it is pushed. I built the application in `app/` with Google Antigravity, an AI coding tool; Claude reviewed and corrected it at my request. On 25 December I added its guided tour, the five goals and the comparison by municipality with Antigravity, from a brief Claude wrote after reviewing the application again; Claude checked them against the paper and the saved runs, and corrected the tour's wording and one label in the library. Claude also drafted the paper, `module_summary.pdf`, to a design I approved (its approach, voice and boundaries), from the notebook's results, my expert review and my point on operators' qualification levels, and checked its figures and quotations against the saved runs and the sources; two further Claude sessions read it against the brief and the rubric (AI readings, not outside reviews). On 18 November Claude revised the paper to a design I approved, adding Table 1 and the supplement, whose intervals and sign tests it computed from the saved runs in `runs/`. A Claude check on 19 November found errors in the paper and none in the supplement; on 30 November Claude fixed them at my word, drafted at my request the future experiment in the paper and the supplement, and applied the corrections of a further Claude reading of those changes. On 23 December, at my word, Claude tested two of the fixes the paper names, in `experiments/`, with the settings and the rules for judging them written down before any result; it wrote that test and ran it in its workspace, and I ran it again on my computer, with the same results in all 140 seasons. Claude also updated the paper, the supplement and the risk register from the test and from the 2026 editions of Landmine Monitor and Clearing the Mines (the notebook, built in October, cites the 2025 editions), and corrected the number of bootstrap resamples the supplement states. That evening a separate Claude session read the paper, the supplement and this repository from scratch (an AI reading, not an outside review); it found a wrong count (the first plan sends survey to 14 zones, not 25), an author missing from a reference, and results that should be stated plainly. Claude confirmed each against the saved runs and the sources, corrected the texts (the notebook's code and outputs are unchanged) and drew the paper's Figure 1 again with larger type. I review the paper, like every change, before it is pushed.
