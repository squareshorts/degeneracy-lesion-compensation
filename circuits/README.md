# Part A: lesion compensation in a trained excitatory/inhibitory circuit

This model is the cortical counterpart of the GPT-2 compensation budget (Part B). It measures the same quantities with the same interventions, so the two systems can be compared directly.

## Model and task

- **Network.** 160 excitatory and 40 inhibitory rate units (ReLU, τ = 50 ms, dt = 10 ms). The recurrent weights obey Dale's law and are initialized with balanced excitation and inhibition. External inputs are excitatory, and each unit receives private noise. The readout sees excitatory rates only and divides them by the pooled excitatory activity, s = σ + mean(r_E). This is the PV-like divisive normalization, the counterpart of LayerNorm.
- **Task.** Delayed center-out reaching to a unit-distance target: cue, delay, go pulse, a minimum-jerk reach, then a hold. Training uses random directions. Testing uses 8 directions × 25 trials with fixed noise. Performance f is the output's projection on the target direction over the last 60 ms (f ≈ 1 for a correct reach).
- **Degeneracy manipulation.** During training, a random fraction p ∈ {0, 0.1, 0.2, 0.3} of excitatory units is silenced for each whole trial. Five seeds per level give 20 networks.

## Lesion and measurements

The lesion silences the k excitatory units with the largest mean direct effect on f (k = 16, i.e. 10% of excitatory units; k = 8 and 32 serve as sensitivity checks). Every measurement is expressed as a fraction of the lesioned units' direct loss, f0 − f_direct.

- **Output-level classes (interventions, same as GPT-2).**
  - *Suppressors:* surviving excitatory units with a negative direct effect, held at their clean rates.
  - *Backups:* surviving units with a positive direct effect, held at their clean rates.
  - *Normalization:* the normalization signal s clamped at its clean values.

  Holding all three must reproduce f_direct exactly, and the run checks this.
- **Circuit-level attribution (exact).** Inputs and noise are identical in the clean and lesioned runs, so each surviving unit's change in pre-activation splits exactly into a part filtered from changed excitatory input and a part filtered from changed inhibitory input. Units active in both runs carry these changes straight to the readout, and units crossing threshold form a small residual. The result is net compensation = excitation change + disinhibition + threshold residual + normalization, an identity the run also checks.
- **Collapse test.** Inhibitory units are held at their clean rates during the lesion. In these networks this silences all excitatory activity: withdrawal of inhibition is necessary for the circuit to keep working at all. This is the inhibition-stabilized regime. It also means that "hold inhibition" cannot serve as a share measure, unlike holding a head in a feedforward transformer, so the attribution above is used instead.
- **Degeneracy.** Lesion synergy D(A, B) between the lesioned set and its 16 strongest positive compensators, using the same definition as in Part B.

## Run

```bash
python -m cortex_ei.train --seed 0 --dropout 0.2 --out nets      # ~3 min CPU per network
python -m cortex_ei.analyze_all --nets nets --out results
```

## Three-area circuit with PV, SST and VIP interneurons

`cortex_ei/hier.py` defines three chained areas, each with 80 excitatory, 8 PV-like, 6 SST-like and 6 VIP-like units.

**Wiring.**

- **Within each area:** the cortical motif of Pfeffer et al. (2013).
- **Feedforward:** each area's excitatory cells drive excitatory and PV cells of the next area, so the next area receives feedforward inhibition.
- **Top-down:** each area sends input to excitatory and VIP cells of the previous area.
- **Locality and inputs:** interneurons project only within their own area, and task inputs reach area 1 only.
- **Readout:** one normalized readout receives the excitatory cells of all three areas.

The connection pattern is fixed, and training adjusts only the strengths of permitted connections.

```bash
python -m cortex_ei.train --arch hier --seed 0 --dropout 0.1 --out nets/three_area   # ~5 min CPU
python -m cortex_ei.analyze_hier_all --nets nets/three_area --out results/three_area
```

The analysis lesions the 8 excitatory units with the largest direct effect in each area in turn, and measures the following for each lesion:

- the output-level interventions;
- an exact attribution of compensation to each presynaptic class × area;
- the change in retained performance when PV, SST, VIP or all interneurons are held at their pre-lesion rates.

## Other analyses

- **Lesion-size sweep:** `python -m cortex_ei.analyze_all --nets nets/single_area --out results/single_area_lesion_sweep --ks 4,8,16,24,32,48,64`
- **First-order (time-resolved linear response) prediction:** `cortex_ei/linear_response.py`; results are in `results/single_area_k16/linear_response.csv`.
