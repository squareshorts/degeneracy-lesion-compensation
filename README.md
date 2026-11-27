# Immediate lesion compensation in language models and cortical circuits

Code, trained networks and results for a comparison of how transformer language models and trained excitatory/inhibitory (E/I) circuits compensate for lesions before any learning.

An exact budget divides the compensation into four terms, each measured by intervention:

- **Release:** components that opposed the lost signal stop opposing it.
- **Recruitment:** latent pathways switch on.
- **Amplification:** relays lose their drive and pass the loss on.
- **Normalization:** the output scale adjusts (LayerNorm in transformers, divisive normalization in the circuits).

## Repository layout

| folder | content |
|---|---|
| `transformers/` | `degeneracy_ioi` package: the IOI and greater-than tasks, resample ablation, the exact self-repair decomposition, the interventional compensation budget, lesion synergy and path patching. Includes tests, Windows/Downloads runners and Colab notebooks. |
| `circuits/` | `cortex_ei` package: the single-area and three-area (PV/SST/VIP) E/I rate circuits, training on delayed center-out reaching, the lesion budget, the exact current attribution and the linear-response theory. Also holds the 35 trained networks and all circuit results. |
| `theory/` | Checks of the mean-field lesion formula against simulated random E/I networks: the original equal-drive check (`meanfield_check.py`) and the positive-operating-point sensitivity analysis (`check_mean_field.py`, output in `mean_field_sensitivity.csv`). |
| `results/transformers/` | Outputs of every transformer run (see below). |
| `transformers/blind_holds/` | Strictly downstream held-out suppressor analysis, fixed five-head comparison, and prompt-level results. |
| `figures/reproduce_figures.py` | Regenerates the five manuscript figures (PDF, written to `figures/figs/`) from the stored results. |

## Transformer results (`results/transformers/`)

| folder | what was run |
|---|---|
| `01_gpt2_ioi_head_scan` | GPT-2 small IOI: self-repair of all 144 heads, LayerNorm clamps, lesion synergy |
| `02_gpt2_ioi_budget` | GPT-2 small IOI: interventional compensation budget for the name movers |
| `03_ioi_replication` | New prompt seeds, GPT-2 medium, Pythia-160M |
| `04_ioi_heldout_and_blind` | Held-out templates; blind (lesion-independent) suppressor selection |
| `05_ioi_path_patching` | Path gain from the lesioned heads into the suppressors |
| `06_ioi_model_series_batch1` | GPT-2 S/M/L and Pythia models; lesion-size sweep |
| `07_ioi_model_series_batch2` | 10 Stanford CRFM GPT-2 seeds, GPT-Neo-125M, Pythia-1B/1.4B (fp16) |
| `08_greater_than` | Greater-than task on 18 models |

Each condition folder contains:

- `baseline.json`: intact performance and the reconstruction check;
- `compensation_budget.json`: the shares removed by each intervention;
- `group_synergy.json`: lesion synergy;
- `compensators.json`: the selected head groups;
- `environment.json`: the software versions used.

## Quick start

```bash
pip install -r requirements.txt

# transformers
cd transformers
python tests/test_toy.py                                   # offline checks on a random toy model
python -m degeneracy_ioi.run_ioi --model gpt2 --out out/gpt2                  # IOI, published circuit
python -m degeneracy_ioi.run_ioi --model gpt2-medium --auto-groups --task greater-than --out out/gt
cd ..

# circuits
cd circuits
python -m cortex_ei.train --seed 0 --dropout 0.1 --out nets/single_area        # ~3 min CPU
python -m cortex_ei.analyze_all --nets nets/single_area --out results/single_area_k16
cd ..

# manuscript figures and the mean-field sensitivity analysis, from the stored results
python figures/reproduce_figures.py .
python theory/check_mean_field.py . > theory/mean_field_sensitivity.csv
```

A CUDA build of PyTorch speeds up the transformer runs considerably. GPT-2 XL did not fit in memory on the hardware used. Pythia-1B and 1.4B were run in half precision (`--dtype float16`).

## Requirements

Python ≥ 3.11, PyTorch, TransformerLens < 4 (version 4 removed `HookedTransformer`), NumPy, pandas, SciPy and matplotlib. See `requirements.txt`.

## License

MIT.
