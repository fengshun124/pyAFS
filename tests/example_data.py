"""Export the synthetic example order as CSVs for tests/reference*.R."""

import sys
from pathlib import Path

import numpy as np

from pyafs.datasets import load_example


def main(directory):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    data = load_example()
    for name, values in (
        ("order.csv", (data.wvl, data.flux)),
        ("lab.csv", (data.wvl, data.lab_flux)),
    ):
        np.savetxt(
            out / name,
            np.column_stack(values),
            delimiter=",",
            header="wv,intens",
            comments="",
            fmt="%.17g",
        )


if __name__ == "__main__":
    main(sys.argv[1])
