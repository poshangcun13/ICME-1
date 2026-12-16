"""Validate paired summaries and combine the conference-model audit results."""

import hashlib
import json

import numpy as np
import pandas as pd

from audit import ARCHITECTURES, DATASETS, HERE, OUT


def verify_checkpoints():
    for model in set(ARCHITECTURES) - {"tfm"}:
        path = HERE / "checkpoints" / model
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        checkpoint = path / manifest["file"]
        digest = hashlib.sha256()
        with checkpoint.open("rb") as handle:
            for block in iter(lambda: handle.read(1024*1024), b""):
                digest.update(block)
        assert checkpoint.stat().st_size == manifest["bytes"]
        assert digest.hexdigest() == manifest["release_sha256"] == manifest["sha256"]


def combine():
    columns = ["same", "independent", "reverse"]
    expected_units = {"mcd": 45, "physio": 106, "A": 20, "B": 20}
    rows = []
    for model in ARCHITECTURES:
        for dataset in DATASETS:
            summary = pd.read_csv(OUT / f"{model}_{dataset}_summary.csv")
            units = pd.read_csv(OUT / f"{model}_{dataset}_units.csv")
            for row in summary.to_dict("records"):
                task = row["task"]
                frame = units[units.task == task].pivot(index=["fold", "unit"], columns="model", values=columns)
                positive, iid = (frame.xs(name, axis=1, level=1) for name in ("associated", "independent"))
                effect = positive.same - positive.reverse - (iid.same - iid.reverse)
                assert effect.index.is_unique and effect.index.get_level_values("unit").is_unique
                assert len(effect) == row["units"] == expected_units[task]
                np.testing.assert_allclose(positive[columns].mean(), [row[f"A_plus_{i}"] for i in columns])
                np.testing.assert_allclose(iid[columns].mean(), [row[f"A_zero_{i}"] for i in columns])
                np.testing.assert_allclose(effect.mean(), row["interaction"])
                np.testing.assert_allclose(row["delta_plus"] - row["delta_zero"], row["interaction"])
                if task == "mcd":
                    # Five 99% intervals give at least nominal 95% family coverage by Bonferroni.
                    generator = np.random.default_rng(20706)
                    draws = generator.integers(0, len(effect), size=(50000, len(effect)))
                    low, high = np.quantile(effect.to_numpy()[draws].mean(axis=1), [.005, .995])
                    row.update(primary_low_99=low, primary_high_99=high)
                rows.append(row)
    result = pd.DataFrame(rows)
    assert len(result) == 20 and not result[["task", "architecture"]].duplicated().any()
    result.to_csv(OUT / "model_dataset_summary.csv", index=False, float_format="%.10f")
    print(result[["architecture", "task", "A_zero_independent", "interaction", "low", "high",
                  "primary_low_99", "primary_high_99"]].round(4).to_string(index=False))


if __name__ == "__main__":
    verify_checkpoints()
    combine()
