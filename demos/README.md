# Run a QVR model

These two demos check the output of a QVR program against a separate calculation. In the calibration example, PyTorch computes a Gaussian posterior and posterior predictive distribution. In the device example, exact enumeration gives the likelihood of the same observations under two assumptions about how device state is shared.

## Calibrate an instrument

Five reference readings relate known settings to noisy measurements. The [QVR model](calibration/calibration.qvr) gives the intercept and slope independent Normal priors and uses a Normal observation law with known scale 0.5. The input type requires five real-valued settings.

From the repository root, run the check with uv. [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

```bash
uv run --locked python demos/calibration/check.py
```

The check evaluates the QVR model at three coefficient pairs and compares the log joints with PyTorch. It also computes the posterior and marginal likelihood analytically. At each coefficient pair, the posterior log density plus the log marginal likelihood of the data recovers the log joint.

At setting 2, a new reading has predictive mean 1.6648 and standard deviation 0.5946. The predictive variance includes posterior uncertainty about the coefficients as well as noise in the new reading.

Run the QVR command line directly to score one of those coefficient pairs.

```bash
uv run --locked qvr run demos/calibration/calibration.qvr calibration \
  --data 'x=[0,0.5,1,1.5,2.5]' --data 'y=[-0.75,0.25,0.6,1.2,2.15]' \
  --site intercept=0.25 --site slope=0.9
```

### Compare generated models

Each command below emits the source for one target and evaluates the same three coefficient pairs using that target's runtime.

```bash
uv run --locked --with 'pyro-ppl==1.9.2' python demos/calibration/check.py --target pyro
uv run --locked --with 'numpyro==0.21.0' python demos/calibration/check.py --target numpyro
uv run --locked --with 'cmdstanpy==1.2.5' python demos/calibration/check.py --target stan
```

The Stan check needs an installed CmdStan toolchain. CmdStanPy uses the installation named by `CMDSTAN`, if set, or looks in the default CmdStan directory. [CmdStan installation](https://mc-stan.org/docs/cmdstan-guide/installation.html)

To inspect the source, run `uv run --locked qvr transpile demos/calibration/calibration.qvr --to stan`. The script checks the generated model's log joint at fixed coefficients. The analytical posterior above uses the known observation scale.

## Compare device fault models

Two devices each report twice. Device 1 reports two positives and device 0 reports two negatives. A faulty device reports positive with probability 0.9, and a working device reports positive with probability 0.1.

The [QVR program](device-faults/device_faults.qvr) compares two models. In `shared`, both reports from a device depend on the same latent fault state, and QVR sums out that state inside the device group. In `independent`, the state is redrawn for each report, so the probability of a positive report is `0.1 + 0.8 * p`, where `p` is the fault probability.

```bash
uv run --locked python demos/device-faults/check.py
```

At `p = 0.25`, the likelihood of the observed reports is 0.1281 under the shared-state model and 0.0441 under the independent-state model. The derivatives of those likelihoods with respect to `p` are 0.3200 and 0.1344. The script computes the likelihood and its derivative through QVR's tensor backend. It checks both against a separate PyTorch calculation that enumerates all assignments.

The [Haskell version of the enumeration](device-faults/Enumerate.hs) computes the likelihoods as exact rationals. It requires only GHC's standard library.

```bash
runghc demos/device-faults/Enumerate.hs
```
