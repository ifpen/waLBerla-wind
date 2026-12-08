# actuatorDiskInterp

Non-regression test of actuator disk with CP/CT interpolation.

Single NREL 5MW turbine using concurrent simulation. It contains all elements
of a complete simulation but in a extremelly coarsen version.

Around 1 minute to run one configuration with CPU (6 procs),
20 seconds on GPU (RTX 2000 Ada).

Possible improvements: include non concurrent app, consider farm.

## Options

- `[EXEC]`: executable (TurbineLBM_GPU_CP or TurbineLBM_CPU_CP).
- `--all`: if activated, run 5, 10, 15 and 20 m/s. By default, only 10 m/s.
- `--plot`: produces plot with thrust and power at the end of post processing.
  Use it to confirm that the imposed CP/CT table is being used (not checked by the script).

## Post-processing

Extracts average thrust and power coefficients and calculate power and thrust.
Compare to reference result in `ref/results.txt`.