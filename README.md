# PlayTrace

[简体中文](README.zh-CN.md) · [Learning notebook](notebooks/gga-playtrace.ipynb) · [Kaggle competition](https://www.kaggle.com/competitions/generalist-gaming-agent)

PlayTrace compares game agents on the same games, seeds and time budgets. It keeps the model warm between policy edits, records raw evidence for each pair, and checks whether an improvement survives new games and longer episodes.

**Start with the [five-cell notebook](notebooks/gga-playtrace.ipynb).** It constructs two synthetic experiments with exactly the same mean gain. A single lucky result fails the stability checks. Smaller gains spread across games pass. The demo runs on a CPU without Kaggle credentials or a model.

## Why use paired tests?

In an earlier experiment, the V6.4 policy beat V6.2 by 0.1181 on a four-game practice screen. The two seed rounds differed sharply (+0.2494 and −0.0131). Four wins and four losses gave a 95% bootstrap interval of [−0.0513, +0.3229]. Both policies scored **0.372** on the public leaderboard. Raw progress on practice games and competition scores have different scales.

PlayTrace starts from the V6.2 opening policy and a V6.6.2 challenger that recalls previously useful clicks and guards navigation keys and links. The challenger has no reported leaderboard score here.

## Run offline

Use Python 3.10–3.12 on macOS or Linux. Python 3.12 is recommended for the Kaggle CLI.

```sh
git clone https://github.com/GodRayyy/gga-playtrace.git
cd gga-playtrace
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./gga check
./gga test
```

The default regression suite uses 14 synthetic cases. It checks action behavior with a stubbed model. Historical replays and integration tests requiring external inputs are skipped when those inputs are absent. To open the demo locally, use a Jupyter editor with this Python environment, or install JupyterLab.

## Compare one policy change

Each branch below starts from the V6.2 baseline. Select one before preparing a lab. For example, run `git switch experiment/temporal-actor`, then `./gga check` and `./gga test`. The builder uses only `workbench/src/strategy.py` for the candidate on these branches. On `main`, it retains the original V6.6.2 experiment.

| Branch | What changes | What to check |
| --- | --- | --- |
| [temporal-actor](https://github.com/GodRayyy/gga-playtrace/tree/experiment/temporal-actor) | Give the fast actor a recent different frame alongside the current image | Accuracy and decision latency |
| [paced-turns](https://github.com/GodRayyy/gga-playtrace/tree/experiment/paced-turns) | Let the actor try a few mouse actions while the planner is busy | Idle time and stale advice |
| [transition-memory](https://github.com/GodRayyy/gga-playtrace/tree/experiment/transition-memory) | Recall how previous inputs changed similar screens | Unproductive loops and mistaken matches |
| [visual-landmarks](https://github.com/GodRayyy/gga-playtrace/tree/experiment/visual-landmarks) | Find planner-selected objects in later frames | Misses after movement and false matches after disappearance |
| [finish-inputs](https://github.com/GodRayyy/gga-playtrace/tree/experiment/finish-inputs) | Use the live input schedule and inference time to protect pending taps, clicks and drags | Interrupted gestures and extra delay |
| [click-verifier](https://github.com/GodRayyy/gga-playtrace/tree/experiment/click-verifier) | Check a proposed click against an enlarged crop when the image has settled | Misplaced corrections and the cost of a second model call |
| [observe-inputs](https://github.com/GodRayyy/gga-playtrace/tree/experiment/observe-inputs) | Allow a fresh observation after an isolated click or drag before asking the actor for another move | Duplicate commands and the cost of waiting for feedback |
| [quick-turns](https://github.com/GodRayyy/gga-playtrace/tree/experiment/quick-turns) | Use the fast actor to continue a settled turn for up to two gestures before the next full review | Time saved, rejected follow-ups and stale instructions |
| [motion-lead](https://github.com/GodRayyy/gga-playtrace/tree/experiment/motion-lead) | Show the actor where moving objects may be when the next input arrives, after checking their motion against earlier pixels | Forecast error, match coverage and extra inference time |
| [click-outcome](https://github.com/GodRayyy/gga-playtrace/tree/experiment/click-outcome) | Compare frames at the time of a click and after a local change, with the newer input marked as pending | False matches from background animation and lost coverage |
| [resume-clicks](https://github.com/GodRayyy/gga-playtrace/tree/experiment/resume-clicks) | Let the fast actor resume after two consecutive planned turns in simple clicking tasks | Recovery after slow decisions and accidental moves in constrained puzzles |
| [pointer-lead](https://github.com/GodRayyy/gga-playtrace/tree/experiment/pointer-lead) | Predict the impact point for a delayed mouse action when four recent frames agree on the motion | Misses after stops, reversals and localization errors |
| [check-handoff](https://github.com/GodRayyy/gga-playtrace/tree/experiment/check-handoff) | Check the first planned mouse target again if the actor kept playing during planning | Stale targets, minor screen shifts and useful commands that were dropped |
| [click-echo](https://github.com/GodRayyy/gga-playtrace/tree/experiment/click-echo) | Mark the last confirmed click on the actor image | Markers that obscure a small target or survive a scene change |
| [action-contract](https://github.com/GodRayyy/gga-playtrace/tree/experiment/action-contract) | Give the actor a condition for applying or ending a planned action | How often a cue expires before the actor can use it |
| [grounded-turns](https://github.com/GodRayyy/gga-playtrace/tree/experiment/grounded-turns) | Ask for a target and a single gesture during a short review | Valid moves completed and reasons for returning to the full planner |
| [action-frames](https://github.com/GodRayyy/gga-playtrace/tree/experiment/action-frames) | Match earlier planner images to confirmed actions | Whether the latest input has appeared on the screen yet |
| [compact-actor](https://github.com/GodRayyy/gga-playtrace/tree/experiment/compact-actor) | Reduce the size of a few images after a slow actor response | Response latency and missed details |
| [stay-in-game](https://github.com/GodRayyy/gga-playtrace/tree/experiment/stay-in-game) | Filter undeclared focus changes and likely external links | Reloads and valid inputs accidentally filtered |
| [decision-clock](https://github.com/GodRayyy/gga-playtrace/tree/experiment/decision-clock) | Report recently observed action and planning times to the planner | Mode selection and time spent waiting |
| [cue-history](https://github.com/GodRayyy/gga-playtrace/tree/experiment/cue-history) | Recover brief local flashes between decisions | Cue order and false alarms from unrelated animation |
| [retry-notes](https://github.com/GodRayyy/gga-playtrace/tree/experiment/retry-notes) | Keep a few failure corrections through a restart in the same game | Corrections reused, withdrawn or carried into another game |
| [planner-detail](https://github.com/GodRayyy/gga-playtrace/tree/experiment/planner-detail) | Keep more pixels in the latest planner image for pointer tasks | Target accuracy and prefill time |
| [direct-play](https://github.com/GodRayyy/gga-playtrace/tree/experiment/direct-play) | Avoid resuming the generic opening sequence during direct play | Spurious start commands and menus that still need help |
| [alternating-review](https://github.com/GodRayyy/gga-playtrace/tree/experiment/alternating-review) | Alternate short and full planning requests during stable play | Complete replies, fallbacks and time to the next action |
| [click-pair](https://github.com/GodRayyy/gga-playtrace/tree/experiment/click-pair) | Compare images at consecutive confirmed clicks in discrete pointer tasks | Receipt timing, crop alignment and extra image cost |

For branches with the [paired warmup](https://github.com/GodRayyy/gga-playtrace/commit/fd48770a79a3f20213aea2ef670434c08b0d105e), the private lab sends one synthetic image to the actor and another to the planner before the first timed game. Check the `GGA_PREFLIGHT` line for the elapsed time. Compare timings within the same runtime version and check whether removing the first pair changes the sign of the result. Warmup applies only to the lab.

The [movement planning example](https://github.com/GodRayyy/gga-playtrace/tree/experiment/guidance-horizon) is a separate exercise using a sample solver. If a trajectory starts with the action already in flight, compare destinations after the next command has had time to move. Run `python -m unittest workbench.test_guidance` on that branch. This example leaves the GPU benchmark unchanged.

The local checks cover code paths and synthetic cases. Use paired runs to measure gameplay. Two useful references are [Goodpjw2008’s repeated leaderboard experiments](https://www.kaggle.com/code/goodpjw2008/gga-many-versions-no-clear-gain) and [the official action timing contract](https://www.kaggle.com/competitions/generalist-gaming-agent/data). These branches contain independent implementations. Their names describe experiments and make no claim about leaderboard scores. The click verification experiment takes inspiration from [PACE](https://arxiv.org/abs/2612.17984).

## Build the GPU lab

Join the competition, accept the [rules](https://www.kaggle.com/competitions/generalist-gaming-agent/rules), and check access to the models and datasets in [inputs.json](runtime/inputs.json). Review the upstream code before executing the generated notebook.

```sh
python -m pip install 'kaggle==2.2.5'
kaggle auth login
./gga upstream
./gga prepare
./gga test
```

The first command after authentication downloads [OZ v22](https://www.kaggle.com/code/ozertuu/gga-agent-0-429/versions/22) into an ignored cache. The builder verifies the source digest, generates a private two-cell lab at `live/gga-playtrace.ipynb` and checks the release candidate against the same policy source. The GPU lab requires Kaggle inputs, the matching runtime and a compatible GPU.

To use the optional Kaggle controls, create a local `.playtrace.json` with `{"owner":"your-kaggle-username"}`. Run `./gga save` to create a **private**, unexecuted notebook named `gga-playtrace`. The tool verifies the saved version and remembers its numeric ID. An existing notebook without a matching local ID requires manual verification. Keep credentials in the Kaggle CLI.

- **Interactive** — Connect a fresh Kaggle Jupyter session. Run both cells once. After editing [the policy](workbench/src), save completed outputs, run `./gga collect`, then `./gga prepare`. Confirm the editor reloaded the new build and run only the second cell. Restart after changing the bootstrap or model.
- **Batch** — `./gga batch` previews the job. Only `./gga batch --run` starts a new GPU session. It consumes quota. Check `./gga remote` and retrieve the exact version with `./gga fetch`. Use `./gga fetch --build BUILD_ID --stage screen` if the local notebook has moved on.

When the lab waits for the model, `GGA_STARTUP` reports elapsed wait time and the most recent checkpoint shard count every minute. A missing count appears as `unknown`. A completed shard count can still precede warmup.

After 12 minutes of waiting for the model, the private lab checks once for unusually slow reads. A run with at least 30 shards ends with `slow_read` if the loader has completed at most 20%, advanced by at most 10% of the total in roughly six minutes and gained at most one shard across samples from the last 100 seconds. Gaps in recent telemetry, a decreasing count or a server restart disable this check. No game has started at this point. The lab records no score and does not start another job.

Otherwise the lab waits up to 60 minutes for the backend. If at least two thirds of the shards have loaded and the count is still advancing over the last ten minutes, the lab allows another ten minutes at a time, up to 100 minutes total. Extensions use GPU quota. Missing progress, a stalled count or a server restart ends the extension policy. The competition entry keeps its original startup settings.

Use `./gga remote --progress` to check the version in the local receipt. The command samples the log for up to six seconds and shows the last startup marker and number of results seen. For a previous stage, use `./gga remote --progress --build BUILD_ID --stage blind`. Missing or partial logs can undercount games. Use `./gga fetch` to verify the batch.

If a batch request has no receipt, `./gga status` reports `request_unconfirmed`. In that case `./gga remote --progress` compares the latest private version with the recorded code and settings. Even a match can come from a previous save. Check the version history before taking further action. The inspection leaves the request in place, so another run stays blocked.

For unattended work, run `./gga fetch --wait 50` after launch to poll the recorded version for up to 50 minutes. The local process can stop at any time without cancelling the Kaggle job. Repeat the command later to resume. A completed fetch compares the saved source and inputs, verifies every episode, then records the stage. A failed run or an invalid archive stays in the private diagnostics directory and cannot pass a gate. The command never relaunches a job.

If Kaggle temporarily denies a status read after confirming the batch is pending, the command allows up to two more polling cycles for that version, 45 seconds apart, within the remaining wait time. An unresolved initial denial, a changed receipt or a verification failure stops the wait. These extra retries apply only to status reads.

## Decide whether to advance

| Stage | Games | Seeds per game | Seconds per arm | Pairs | Command |
|---|---:|---:|---:|---:|---|
| Screen | 4 | 2 | 90 | 8 | `./gga prepare` |
| Held-out games | 8 | 3 | 120 | 24 | `./gga prepare blind` |
| Long episodes | 4 | 3 | 600 | 12 | `./gga prepare long` |

For each stage, execute the prepared lab, save it and run `./gga collect`, or fetch a batch. Inspect `./gga status` before advancing. Each stage has paired checks for wins, intervention coverage and runtime failures. The last two also require a mean normalized gain of at least 0.01 and no negative seed-round mean. The held-out stage requires a strictly positive bootstrap lower bound. These thresholds are experimental. Repeated tuning on the same held-out games weakens their value as a control.

After a stage has been archived, run `./gga diagnose` or `./gga diagnose --build BUILD_ID --stage screen`. It compares paired outcomes halfway through, five seconds before the end, before the first intervention and at the finish. Interim estimates use the action application frame or the next observation as a conservative bound. The report lists sample counts and lag, skips missing observations and weights games equally. Trigger groups can overlap. The command comparison uses the first three non-skip actions before the first intervention, or across the episode when no intervention occurred. It compares tools and parameters in order, ignores timing, and counts even a one-pixel difference. These comparisons describe variability and do not establish causation or change the gates.

A build fingerprints the source, runtime, test protocol and trial. Resume a partial run under the same build. Use `--trial r2` on every prepare command to record a fresh run on the same games and seeds. Model sampling and timing can still vary. Raw ZIPs, schedules, source snapshots and reports stay under `outputs/scorebook/playtrace/`. After every gate passes, `./gga freeze` produces a local evidence record. No command submits an entry to the competition.

## Sources and licensing

Original PlayTrace code is released under the [MIT License](LICENSE). The public repository excludes competition data, game assets, saved sessions, model weights and the upstream notebook. The private builder adapts [Ertuğrul Özer’s v22 agent](https://www.kaggle.com/code/ozertuu/gga-agent-0-429/versions/22), with the actor/coach work by kindasomethin, QwenFN by nihilisticneuralnet, sample solvers by Tong Hui Kang and inference resources by dfranzen and contributors. See [credits and changes](runtime/credits.json) and [input references](runtime/inputs.json). Upstream code, models, datasets and dependencies retain their own terms. Review those terms before redistributing any generated artifact.
