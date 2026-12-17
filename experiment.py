"""Запуск із теки проєкту: python experiment.py --verify"""
import os
# Обмежуємо потоки лише в процесі цього скрипту для малих матриць.
if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import sys
import numpy as np
from henon_esn import Protocol, Reservoir, TrainedModels, henon, split, metrics

BASE = Path(__file__).resolve().parent
REFERENCE = BASE / "reference"
MODELS = ("linear", "lag", "static", "esn", "quadratic")


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(rows, by):
    """Середнє метрик за запусками, а не метрика усередненого прогнозу."""
    groups = {}
    for row in rows:
        groups.setdefault((row[by], row["model"]), []).append((row["r2"], row["rmse"]))
    summary = []
    for (value, name), pairs in groups.items():
        r2, rmse = np.array(pairs).T
        summary.append({by: value, "model": name, "n": len(pairs),
                        "r2_mean": r2.mean(), "r2_sd": r2.std(ddof=1),
                        "rmse_mean": rmse.mean(), "rmse_sd": rmse.std(ddof=1)})
    return summary


def run(out, p):
    out.mkdir(parents=True, exist_ok=True)
    points = henon(p)
    np.savetxt(out / "henon.csv", points, delimiter=",", header="x,y", comments="", fmt="%.17g")
    main = split(points[:, 0], p)
    train_start = main.start + p.washout
    pairs = []
    for t in range(main.start, main.first_test_t + p.test):
        phase = "warmup" if t < train_start else "train" if t < main.first_test_t else "test"
        pairs.append(dict(t=t, phase=phase, x_t=points[t, 0], x_next=points[t+1, 0]))
    write_table(out / "split.csv", pairs)

    reservoirs = [Reservoir.create(p, seed) for seed in range(p.runs)]
    raw, predictions, clean = [], [], []
    for index in range(p.windows):
        window = split(points[:, 0], p, index)
        for seed, reservoir in enumerate(reservoirs):
            trained = TrainedModels(window, reservoir, p)
            # Для кожного seed одна форма шуму, масштабована за рівнями.
            rng = np.random.Generator(np.random.PCG64(p.noise_seed + seed))
            z = rng.standard_normal(p.test)
            for pct in (p.noise_pct if index == 0 else (0,)):
                observed = window.test + z * (pct / 100.0) * trained.sigma
                forecasts = trained.predict(observed)
                for name in MODELS:
                    r2, rmse = metrics(window.test_target, forecasts[name])
                    score = dict(window=index, seed=seed, noise_pct=pct, model=name,
                                 r2=r2, rmse=rmse)
                    if index == 0:
                        raw.append(score)
                    if pct == 0:
                        clean.append(score)
                if index == 0:
                    for i in range(p.test):
                        predictions.append(dict(
                            seed=seed, noise_pct=pct, t=window.first_test_t + i,
                            x_observed=observed[i], target=window.test_target[i],
                            **{name: forecasts[name][i] for name in MODELS}))

    summary = summarize(raw, "noise_pct")
    windows = summarize(clean, "window")
    for name, rows in (("summary", summary), ("metrics", raw), ("predictions", predictions),
                       ("window_means", windows), ("window_runs", clean)):
        write_table(out / (name + ".csv"), rows)
    info = dict(protocol=asdict(p), python=sys.version, platform=platform.platform(),
                numpy=np.__version__, rng="PCG64", input_sd=float(main.train.std()),
                series_sha256=hashlib.sha256(points.astype("<f8").tobytes()).hexdigest())
    (out / "protocol.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return summary, windows


def verify(out):
    """Порівняння із зафіксованими даними з архіву з урахуванням похибок BLAS."""
    if not (REFERENCE / "protocol.json").exists():
        raise FileNotFoundError("For --verify, extract the complete ZIP including reference/.")
    current, expected = [
        json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
        for folder in (out, REFERENCE)]
    for key in ("protocol", "series_sha256"):
        if current[key] != expected[key]:
            raise ValueError("Reference mismatch: " + key)
    for table in ("summary", "metrics", "predictions", "window_runs", "window_means", "split"):
        a, b = [read_table(folder / (table + ".csv")) for folder in (out, REFERENCE)]
        if len(a) != len(b) or a[0].keys() != b[0].keys():
            raise ValueError("Wrong table shape: " + table)
        for col in b[0]:
            if col in ("model", "phase", "seed", "window", "t", "n", "noise_pct"):
                if [row[col] for row in a] != [row[col] for row in b]:
                    raise ValueError(table + ": " + col)
            else:
                np.testing.assert_allclose([float(row[col]) for row in a],
                                           [float(row[col]) for row in b],
                                           rtol=1e-7, atol=1e-8, equal_nan=False,
                                           err_msg=table + ": " + col)
    print("OK: protocol, trajectory hash, splits, predictions and metrics match reference.")


def main():
    parser = argparse.ArgumentParser(description="Henon ESN: reproduce results and figures.")
    parser.add_argument("--out", type=Path, default=BASE / "results", help="Output directory")
    parser.add_argument("--no-plots", action="store_true", help="Run with NumPy only")
    parser.add_argument("--verify", action="store_true", help="Compare with reference CSV files")
    args = parser.parse_args()
    out = args.out.resolve()
    if out == REFERENCE.resolve() or REFERENCE.resolve() in out.parents:
        parser.error("Choose a directory outside reference/.")
    summary, windows = run(out, Protocol())
    print("noise %   model          R2 mean     SD       RMSE mean    SD")
    for r in summary:
        if r["noise_pct"] == 0 or r["model"] == "esn":
            print("{noise_pct:>6}    {model:<12} {r2_mean:9.6f} {r2_sd:9.6f} "
                  "{rmse_mean:10.6f} {rmse_sd:9.6f}".format(**r))
    print("Means over clean windows (each window first averaged over seeds):")
    for name in MODELS:
        values = [row["r2_mean"] for row in windows if row["model"] == name]
        print(f"{name:12s} R2={np.mean(values):.6f} range=[{min(values):.6f}, {max(values):.6f}]")
    if args.verify:
        verify(out)
    if not args.no_plots:
        from figures import draw
        draw(out)
    print("Output:", out)


if __name__ == "__main__":
    main()
