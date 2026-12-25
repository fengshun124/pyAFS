"""Compare noise-aware seeds and probabilistic refits on known continua."""

import numpy as np

from pyafs import afs, alsfs


def benchmark(snr, count, width, trials=20):
    x = np.linspace(5000, 5010, 800)
    lab = 100 - (x - 5005) ** 2
    truth = 5 + 1.4 * lab + 0.6 * (x - 5005)
    err = truth / snr
    signal = truth.copy()
    if count:
        centers = np.linspace(5000 + 5 / count, 5010 - 5 / count, count)
        profiles = np.exp(-0.5 * ((x[:, None] - centers) / width) ** 2)
        signal *= np.exp(-0.3 * profiles.sum(axis=1))
    for method, args in ((afs, {}), (alsfs, {"lab_flux": lab})):
        for selection in ("noise_aware", "probabilistic"):
            errors = []
            unconverged = 0
            for seed in range(trials):
                y = signal + np.random.default_rng(seed).normal(size=x.size) * err
                result = method(
                    x,
                    y,
                    **args,
                    flux_err=err,
                    mode="enhanced",
                    selection_method=selection,
                )
                errors.append(100 * (result.blaze / truth - 1))
                unconverged += result.diagnostics.refinement_converged is False
            rms = np.sqrt(np.mean(np.square(errors), axis=1))
            print(
                f"{snr:3} {count:3} {method.__name__:5} {selection:13} "
                f"{np.mean(errors):8.4f} {rms.mean():8.4f} {unconverged:4}"
            )


if __name__ == "__main__":
    print("S/N   N fit   selection       bias %    RMS % capped")
    for snr in (50, 150, 300):
        benchmark(snr, 0, 0)
    for count, width in ((1, 0.7), (12, 0.04), (100, 0.04)):
        benchmark(100, count, width)
