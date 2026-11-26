# Degeneracy in GPT-2 small: self-repair, normalization, and lesion synergy (Part B)

This pipeline measures immediate compensation after a lesion in GPT-2 small on indirect-object identification (IOI). It tests whether part of that compensation runs through LayerNorm's divisive gain control, the transformer counterpart of PV-mediated divisive normalization in the cortical model (Part A).

## Install and run

Simplest route: save `run_from_downloads.py` and `degeneracy_ioi.zip` in your Downloads folder and run `python ~/Downloads/run_from_downloads.py`. It unpacks the package, installs missing dependencies, runs the checks and the GPT-2 experiment, and writes `degeneracy_results_gpt2_<time>.zip` to Downloads. To use GPT-2 weights you downloaded yourself, put them in `Downloads/gpt2/` (a Hugging Face folder with `config.json`).

Manual route:

```bash
pip install -r requirements.txt
python tests/test_toy.py                     # offline identity checks on a random toy model (~10 s)
python -m degeneracy_ioi.run_ioi --toy --out results/toy          # full pipeline, toy model
python -m degeneracy_ioi.run_ioi --model gpt2 --n-prompts 200 --scan --out results/gpt2
```

On a laptop CPU a GPT-2 run takes about 5 minutes. The self-repair scan of all 144 heads is opt-in with `--scan` and adds about 20 minutes. Add `--no-pairwise` to skip the single-head synergy matrices. For other TransformerLens models with LayerNorm (e.g. `pythia-160m`), add `--auto-groups`. That flag takes the top-3 heads by clean direct effect as group A and the heads that pick up the most direct effect when A is ablated as group B.

## What is computed

**Task and lesion.** Each IOI prompt (e.g. "When Mary and John went to the store, John gave a drink to") is paired with an ABC corruption: the same template with three fresh names. A head is lesioned by resample ablation, which replaces its `hook_z` with the value from the corrupt prompt. This removes the information the head carries without pushing activations off-distribution, as zero ablation does (`--method zero` is available for comparison). Performance is the logit difference LD = logit(IO) − logit(S) at the final position.

**Exact self-repair decomposition.** Let r_c be component c's output, centred and projected onto the answer direction, and let s be the final LayerNorm scale. Then LD = Σ_c r_c / s + const holds exactly, and for an ablated run

```
ΔLD = Σ_c (r_c^abl − r_c^clean) / s_clean  +  R^abl (1/s_abl − 1/s_clean)
```

The ablated head's own term is its change in direct effect, ΔDE. Self-repair, SR = ΔLD − ΔDE (Rushing & Nanda, 2024), therefore splits exactly into a downstream-attention term, an MLP term and a LayerNorm term. The tests check that the residual is zero.

**Normalization by intervention.** Each head ablation is repeated with the final LayerNorm scale clamped to its clean value (`self_repair_frozen_final`) and with every LayerNorm scale clamped (`self_repair_frozen_all`). The gap between free and clamped self-repair is the share of compensation carried by normalization. This comes from an intervention, not from reading off the decomposition.

**Lesion synergy (degeneracy).** For disjoint element sets A and B, with deficit Δ_X = f(intact) − f(X lesioned),

```
D(A,B) = [Δ_{A∪B} − Δ_A − Δ_B] / f(intact)
```

D > 0 means each set partly covers for the other's loss, which is the multiple-lesion signature of degeneracy (Price & Friston, 2002; Noppeney et al., 2004). The same function applies unchanged to the spiking model, with lesion = silencing a neuron cluster and f = readout performance. D is computed for the name movers versus the backup name movers of Wang et al. (2023), with LayerNorm free, final-clamped and all-clamped, and pairwise over single heads.

**Compensation budget (interventions).** With the name movers A lesioned, total compensation is C = f(A) − f_direct, where f_direct is the performance predicted from A's own direct-effect change with nothing downstream responding. Each mechanism is then removed while A stays lesioned: the suppressors (negative name movers 10.7, 11.10) held at their clean outputs, the backup heads held at clean outputs, or every LayerNorm scale clamped. Its share is the fraction of C that disappears. Holding all three at once bounds their interaction. Holding every downstream head and MLP must reproduce f_direct exactly, which the run reports as a check.

## Replication batch

`run_replication.py` (kept in Downloads next to `run_from_downloads.py`) reruns the compensation budget and the backup-group synergy for five conditions: two new prompt seeds, six held-out sentence templates (`--templates heldout`), GPT-2 medium and Pythia-160m. For models other than GPT-2 small, the groups are found automatically. A is the three heads with the largest clean direct effect. The suppressors are the compensating heads whose clean direct effect is negative, and the backups are those whose clean direct effect is positive. `python -m degeneracy_ioi.summarize <batch_dir>` writes `summary.csv` and `fig_budget_shares.png`.

## Checks to run on the first GPT-2 run

- `baseline.json`: the clean logit difference should be around 3–4 with accuracy near 1, and `reconstruction_max_abs_error` should be ≲1e-3.
- `compensators.json`: heads 10.10, 10.6, 10.2, 10.1, 11.2 should appear among the top compensators when name movers 9.9, 9.6 and 10.0 are ablated. If they don't, check the dataset before interpreting anything else.
- `head_scan.csv`: the name movers should show strongly negative `dDE` with positive self-repair. The negative name movers (10.7, 11.10) should behave differently.

## Prediction tested

If normalization is a shared compensatory mechanism, clamping LayerNorm should (i) lower self-repair for heads with a large ΔDE by a consistent fraction and (ii) lower D(name movers, backup name movers). The parts of D that survive clamping measure degeneracy carried by dedicated backup pathways. Part A gets the matching manipulation: clamp PV-mediated divisive gain at its pre-lesion value.

## Files

| file | content |
|---|---|
| `degeneracy_ioi/ioi_data.py` | IOI prompts, ABC corruptions, single-token name filter |
| `degeneracy_ioi/selfrepair.py` | projections, ablation and LayerNorm-clamp hooks, exact decomposition, compensator search |
| `degeneracy_ioi/degeneracy.py` | lesion synergy D, pairwise matrices, bootstrap CIs |
| `degeneracy_ioi/run_ioi.py` | command-line experiment and figures |
| `degeneracy_ioi/toy.py` | random toy transformer with a word-level tokenizer, for offline tests |
| `tests/test_toy.py` | reconstruction, decomposition closure, LayerNorm clamp, null ablation, D symmetry |

## Known limits

- Models using RMSNorm (Llama, Mistral) need a variant of the decomposition without centring. The code raises an error rather than returning wrong numbers.
- The full cache for 200 prompts takes about 1 GB of RAM on GPT-2 small. Reduce `--n-prompts` if needed.
- D is normalised by mean intact performance and becomes unstable when that is near zero. This is why the toy model's D values mean nothing.

## References

- Wang, K. et al. (2023). Interpretability in the wild: a circuit for indirect object identification in GPT-2 small. ICLR.
- Rushing, C. & Nanda, N. (2024). Explorations of self-repair in language models. ICML.
- McGrath, T. et al. (2023). The Hydra effect: emergent self-repair in language model computations. arXiv:2307.15771.
- Price, C. J. & Friston, K. J. (2002). Degeneracy and cognitive anatomy. Trends Cogn. Sci. 6, 416–421.
- Noppeney, U., Friston, K. J. & Price, C. J. (2004). Degenerate neuronal systems sustaining cognitive functions. J. Anat. 205, 433–442.
- Barrett, D. G. T., Denève, S. & Machens, C. K. (2016). Optimal compensation for neuron loss. eLife 5, e12454.
