# An agent's word is not evidence

Two small checks for agent systems: is the work finished, and does a proposed change hold up beyond the cases that prompted it?

An agent can say it finished when it didn't, and it can defend its own proposed fix. If your system stores those answers as status, failed runs get recorded as successes. Here the agent makes neither call. Code outside it checks the answer's citations and figures, checks that the saved files match the record written at the end of the save, and replays a proposed change on a second set of cases, kept aside for that.

## A fix that looked perfect

The example is a made-up parcel depot. Its rule is to phone the customer when a parcel is 30 minutes late. That's too slow for fragile parcels, and three of them were missed. Two fixes are proposed. All nine cases are in [`evidence_run.py`](examples/evidence_run.py):

| Proposed rule | The 3 missed cases | 6 cases kept aside | Decision |
|---|---|---|---|
| Call after 10 minutes, for every parcel | 0 to 3 right | 5 to 4 right | Rejected |
| Call after 10 minutes, for fragile parcels only | 0 to 3 right | 5 to 6 right | Passed |

On the three missed cases, the two rules look the same. The first one also starts phoning people about ordinary parcels that are 14 or 22 minutes late, and only the cases kept aside show it.

The gate has to be as suspicious of the tested code. If a case has no correct answer on file, the code can still report that it passed. That report is ignored, the case blocks the change, and [a test](tests/unit/test_holdout_gate.py) keeps it that way.

## Run it

These commands are for bash or zsh. The install step may download PyYAML, pytest and what they depend on. After that the example needs no network, no API key and no model.

```bash
python3 --version   # tested on 3.12, and older versions won't install
python3 -m venv .venv
source .venv/bin/activate
pip install ".[test]"
python examples/evidence_run.py
python -m pytest
```

The example prints five steps. It refuses a prompt with an unsupported claim, turns down an answer that says "All figures verified" and has one wrong, seals a good answer, kills a second process halfway through a save, and then compares the two rules above. The two agent answers are made up and saved in [`recorded_answers.json`](examples/recorded_answers.json). The checks run for real.

## How it decides

**Is the work finished?** The example first checks the answer's citations and figures: every cited fact must be one it was given, and every figure in the body, if written in digits, must appear in the fact the answer names for it. That check is in [`evidence_run.py`](examples/evidence_run.py). Then [`seal.py`](src/apps_rg/runtime/mandatory_outputs/seal.py) saves the files. It deletes the old completion record first and writes the new one last, with a hash of every file. If the process dies in between, there is no record, and the check that comes with it reports the result as unfinished. Whatever reads the result has to call that check first.

**Does the change hold up?** [`holdout_replay.py`](src/apps_eval/holdout_replay.py) runs the old and new versions on both sets of cases. It hands the tested code each case without its correct answer or its id. The change is rejected if it does worse on the cases kept aside, or if its reported cost or delay on them rises by more than a set limit, 10% unless you change it.

## What it doesn't do

- It checks citations and figures, not meaning. A false sentence with no digits in it, citing a real fact, gets through.
- The hashes catch damage and careless edits. Anyone who can write the files can also write a new record.
- After a crash the check says the result is unfinished, but it can't bring back the previous one.
- The tested code runs in the same process and reports its own cost and delay, so don't run code you don't trust.
- A change can pass by doing better on the missed cases and only matching the old score on the others. If you want a gain on both, set `require_strict_holdout_gain`.
- Six cases show how the check works. They say nothing about accuracy on real work.
- It refuses a kept-aside case that is identical to a missed one. It can't tell whether the person or agent proposing the change had already seen the rest, or how often you've tuned against them.

Before using this for decisions that matter, I'd measure cost and delay outside the tested code, sign the records, and replace the kept-aside cases on a schedule.

MIT licensed. Amit Ayer, 2026.
