# Sensitivity analysis

All calculations use cached classifications and make no API calls.
Diffusion varies the propagation lambda (restart is 1-lambda) and assigns either stored weights or weight one to each deduplicated typed edge.
Splitting varies the four deterministic partition thresholds for the paired local outcome.

## appalti_it

- Canonical diffusion: mean H_global = 0.4565 at lambda = 0.50 with stored weights.
- Across diffusion settings: mean H_global = 0.4477–0.4642.
- Canonical deterministic thresholds: 12 proposals, paired reduction = 26.5%.
- Across threshold settings: 7–16 proposals; paired reduction = 15.3%–31.4%.

## fdi_screening

- Canonical diffusion: mean H_global = 0.5845 at lambda = 0.50 with stored weights.
- Across diffusion settings: mean H_global = 0.5514–0.6040.
- Canonical deterministic thresholds: 4 proposals, paired reduction = 14.5%.
- Across threshold settings: 3–6 proposals; paired reduction = 11.9%–20.4%.
