# Held-out suppressor analysis

This module reruns the name-prediction and year-comparison interventions with
heads selected on intact calibration prompts. A held head must lie **strictly
after** the first lesioned layer. Heads in that first attention layer run in
parallel with the lesioned heads and cannot respond to their activity.

## Reproduce

Use Python and the versions in `environment.json`, and download the public
checkpoint revisions in `checkpoints.json`. From the repository root, repeat
this invocation for `gpt2`, `gpt2-medium`, and `pythia-160m`:

```sh
python transformers/blind_holds/run_corrected.py --repo . --model gpt2 \
    --model-path /path/to/pinned/gpt2-snapshot --out rerun --n 200 --batch-size 16
python transformers/blind_holds/summarize_results.py rerun --out rerun/tables
```

Use the same output directory for the three checkpoint runs. The tests run
from this directory with `python -m unittest -v test_corrected.py`.
The analysis uses the existing `transformers/degeneracy_ioi` implementation of
resampling, score projections and intervention hooks.

## Outputs

- `results/primary`: outputs and group diagnostics for the two strongest
  negative-effect heads strictly downstream of the earliest lesion.
- `results/support_restricted`: outputs for the strongest fully matchable
  negative-effect pair. Its estimand differs from the extreme-head comparison
  when the latter lacks two eligible controls.
- `results/calibration`: intact prompt lists, all clean head effects and fixed
  group selections, before held-out interventions.
- `results/medium_factorial`: both the two-head and the fixed original five-head
  GPT-2 medium holds on the same prompts, separately for original and held-out
  IOI templates. The original-domain comparison reuses calibration prompts.
- `results/tables`: compact condition summaries, percentage-point task
  contrasts, and the two-versus-five-head comparison.

Each prompt-level file retains the intact score, directly predicted score,
lesioned score, held scores and numerical reference check. The tables report
hold effects in logits and as percentages of the mean intact score. Ratios to
direct loss are also retained for continuity with the earlier IOI budgets; the
direct-loss denominator is small on year comparison. Bootstrap intervals
sample prompts conditional on the fixed model, groups and prompt domain.
The calibration opposition percentage divides the strongest eligible head's
mean intact direct effect by the mean intact score on those same prompts.
