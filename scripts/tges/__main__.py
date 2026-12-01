"""Construct a frozen PLUMED field from a grid or one stationary calibration block."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .field import Field, write_atomic
from .target import estimate_block, fit_grid


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def save_state(path, state):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        with staging.open("wb") as stream:
            np.savez_compressed(stream, **state)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "input",
        type=Path,
        help="NPZ with phi in kBT, or samples and logweights, plus geometry",
    )
    p.add_argument("output", type=Path, help="destination for the frozen TGES field")
    p.add_argument("--mode", choices=("tges", "grid", "flat"), default="tges")
    p.add_argument(
        "--eta",
        type=float,
        default=0.2,
        help="minimum independent cell weight ESS fraction",
    )
    p.add_argument(
        "--cap", type=float, help="smooth energy cap in kBT before optional damping"
    )
    p.add_argument(
        "--previous", type=Path, help="frozen field for a blockwise damped update"
    )
    p.add_argument(
        "--mix", type=float, default=1.0, help="fraction of the new scalar field"
    )
    p.add_argument(
        "--state",
        type=Path,
        help="save reconstructible mesh, calibration and optimization state",
    )
    p.add_argument(
        "--prior",
        choices=("global", "local"),
        default="global",
        help="weighted-count pseudocount or local importance-weight pseudocount",
    )
    args = p.parse_args()
    receipt = Path(str(args.output) + ".json")
    paths = [
        f.resolve()
        for f in (args.input, args.previous, args.output, args.state, receipt)
        if f is not None
    ]
    if len(paths) != len(set(paths)):
        p.error(
            "input, previous field, output, receipt and state require distinct paths"
        )

    previous = Field.read(args.previous) if args.previous else None
    with np.load(args.input, allow_pickle=False) as z:
        names = z["names"].tolist()
        limits = z["limits"]
        periodic = z["periodic"].tolist()
        kbt = float(z["kbt"])
        info, counts = {}, {}
        if "phi" in z:
            phi = z["phi"]
        else:
            phi, info, counts = estimate_block(
                z["samples"],
                z["logweights"],
                limits,
                z["shape"],
                periodic,
                prior=args.prior,
            )
        options = {
            k: z[k]
            for k in (
                "domain",
                "scale",
                "source",
                "sink",
                "demand",
                "levels",
                "diffusivity",
            )
            if k in z
        }
        field, detail, state = fit_grid(
            names,
            limits,
            periodic,
            phi,
            kbt,
            mode=args.mode,
            eta=args.eta,
            cap=args.cap,
            previous=previous,
            mix=args.mix,
            **options,
        )

    metadata = dict(
        schema=1,
        phase="frozen",
        input_sha256=digest(args.input),
        previous_sha256=digest(args.previous) if args.previous else None,
        names=names,
        limits=limits.tolist(),
        periodic=periodic,
        kbt=kbt,
        eta=args.eta,
        cap_kbt=args.cap,
        **info,
        **detail,
    )
    if args.state:
        save_state(
            args.state,
            {
                **state,
                **counts,
                **options,
                "coefficients": field.coefficients,
                "limits": limits,
                "names": np.array(names),
                "periodic": np.array(periodic),
                "kbt": kbt,
            },
        )
        metadata["state_sha256"] = digest(args.state)
    field.write(args.output)
    metadata["field_sha256"] = digest(args.output)
    write_atomic(receipt, json.dumps(metadata, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
