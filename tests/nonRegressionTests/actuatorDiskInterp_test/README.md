# actuatorDiskInterp_test

Non-regression test of actuator disk with CP/CT interpolation.

Single NREL 5MW turbine using concurrent simulation.

Around 1 minute to run one case with CPU, 20 seconds on GPU (RTX 2000 Ada).

## Options

- `[CPU|GPU]`: run CPU (default) or GPU application.
- `--concurrent`: run concurrent app.
- `--all`: if activated, run 5, 10, 15 and 20 m/s. By default, only 10 m/s.
- `--plot`: produces plot with thrust and power at the end of post processing.
  Use it to confirm that the imposed CP/CT table is being used.

## Post-processing

Extracts average thrust and power coefficients and calculate power and thrust.
Compare to reference result in `ref/results.txt`.