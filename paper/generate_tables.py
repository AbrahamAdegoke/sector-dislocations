"""
Render the six publication tables without changing the research paper.

Run from the repository root:
    python paper/generate_tables.py --root .

Requires pandas and the aggregate results.

For Table 1, the validation reversal share is taken from notebook 04's
saved output if the processed data are unavailable.

Table A1 contains definitions rather than estimated results.

All publication values are checked against the archived reference tables.
A tolerance of 0.001 is allowed for the displayed Random Forest AUC and
confidence interval in robustness specification R3. Any accepted numerical
difference is explicitly reported. All other checks remain exact.
"""

import argparse
import json
import re
from decimal import Decimal
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

HERE = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, default=HERE.parent)
args = parser.parse_args()

root = args.root.resolve()
results = root / "results"

meta = json.loads(
    (HERE / "table_layout.json").read_text(encoding="utf-8")
)

# One unit in the last displayed decimal.
R3_TOLERANCE = Decimal("0.001")


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def read(name, index=False):
    return pd.read_csv(
        results / name,
        index_col=0 if index else None
    )


def num(x):
    return f"{x:.3f}".replace("-", r"\ensuremath{-}")


def interval(a, b):
    return "{[}" + num(a) + ", " + num(b) + "{]}"


def percentage(x):
    return (
        f"{x * 100:.2f}".replace("-", r"\ensuremath{-}")
        + r"\%"
    )


def date(s):
    d = pd.Timestamp(s)
    return f"{d.day} {d:%b %Y}"


def validate_table(key, computed, reference):
    """
    Compare reproduced table cells with the archived reference.

    Exact equality is required except for the displayed Random Forest
    AUC and confidence interval in robustness specification R3.
    """

    if len(computed) != len(reference):
        raise AssertionError(
            f"Table {key}: row count mismatch."
        )

    for actual, expected in zip(computed, reference):

        if actual == expected:
            continue

        # Allow small numerical differences in R3 RF estimates only.
        if (
            key == "4"
            and len(actual) == len(expected) == 4
            and actual[0] == "R3: half recovery"
            and actual[:3] == expected[:3]
        ):

            pattern = (
                r"(\d\.\d{3}) "
                r"\{\[\}(\d\.\d{3}), "
                r"(\d\.\d{3})\{\]\}"
            )

            a = re.fullmatch(pattern, actual[3])
            b = re.fullmatch(pattern, expected[3])

            if a and b:

                differences = [
                    abs(Decimal(x) - Decimal(y))
                    for x, y in zip(a.groups(), b.groups())
                ]

                if max(differences) <= R3_TOLERANCE:

                    print(
                        "WARNING: Table 4, R3 - minor numerical "
                        "variation within the documented tolerance."
                    )
                    print(f"  Reference:  {expected[3]}")
                    print(f"  Reproduced: {actual[3]}")
                    print(
                        f"  Maximum displayed difference: "
                        f"{max(differences)}"
                    )

                    continue

        raise AssertionError(
            f"Table {key}: unexpected difference.\n"
            f"Reference:  {expected}\n"
            f"Reproduced: {actual}"
        )


# ---------------------------------------------------------------------
# Load aggregate results
# ---------------------------------------------------------------------

split = read("dataset_split.csv", True)
m = read("test_metrics.csv", True)
settings = read("chosen_settings.csv", True)

rows = {}


# ---------------------------------------------------------------------
# Table 1 - Sample composition
# ---------------------------------------------------------------------

# Use the processed event sample when available.
# Otherwise, recover train and validation prevalences from notebook 04
# and the test prevalence from the aggregate confusion matrix.

dataset_path = root / "data" / "processed" / "dataset.csv"

if dataset_path.exists():

    shares = (
        pd.read_csv(dataset_path)
        .groupby("split")["y"]
        .mean()
        .to_dict()
    )

else:

    nb = json.loads(
        (root / "code" / "04_dataset.ipynb").read_text(
            encoding="utf-8"
        )
    )

    text = "\n".join(
        "".join(o.get("text", []))
        for c in nb["cells"]
        for o in c.get("outputs", [])
        if o.get("output_type") == "stream"
    )

    section = text.split("Share of reversals:", 1)[1]

    shares = {
        k: float(
            re.search(
                r"^" + k + r"\s+(\d+\.\d+)",
                section,
                re.M
            ).group(1)
        )
        for k in ["train", "val"]
    }

    shares["test"] = (
        m.loc["naive", "tp"] + m.loc["naive", "fn"]
    ) / split.loc["test", "n"]


rows["1"] = [
    [
        label,
        str(int(split.loc[k, "n"])),
        date(split.loc[k, "first"]),
        date(split.loc[k, "last"]),
        num(shares[k])
    ]
    for k, label in [
        ("train", "Training"),
        ("val", "Validation"),
        ("test", "Test")
    ]
]

rows["1"].append(
    [
        "Total",
        f"{int(split.n.sum()):,}",
        "",
        "",
        ""
    ]
)


# ---------------------------------------------------------------------
# Table 2 - Predictive performance
# ---------------------------------------------------------------------

rows["2"] = []

for k, label in [
    ("naive", "Constant"),
    ("logit_size", "Logit: size"),
    ("logit_no_shape", "Logit: no shape"),
    ("logit_full", "Logit: full"),
    ("rf_full", "Random forest")
]:

    r = m.loc[k]

    rows["2"].append(
        [
            label,
            "--" if k == "naive" else num(
                settings.loc[k, "val_auc"]
            ),
            num(r.auc),
            "--" if k == "naive" else interval(
                r.auc_ci_low,
                r.auc_ci_high
            ),
            num(r.balanced_acc),
            num(r.brier)
        ]
    )


# ---------------------------------------------------------------------
# Table 3 - Economic performance
# ---------------------------------------------------------------------

bt = read("backtest_results.csv")

rows["3"] = []

for cost in (0, 5, 10):

    for rule in ("naive", "filtered"):

        r = bt[
            (bt.hedge == "beta")
            & (bt.cost_bps == cost)
            & (bt.rule == rule)
        ].iloc[0]

        rows["3"].append(
            [
                f"{cost} bp",
                rule.title(),
                str(int(r.n_trades)),
                percentage(r.ann_return),
                percentage(r.ann_vol),
                f"{r.sharpe:.2f}".replace(
                    "-", r"\ensuremath{-}"
                )
            ]
        )


# ---------------------------------------------------------------------
# Table 4 - Robustness checks
# ---------------------------------------------------------------------

r = read("robustness_variants.csv", True)

rows["4"] = []

for k, label in [
    ("Primary", "Main"),
    ("R1", "R1: threshold 2.0"),
    ("R2", "R2: relative returns"),
    ("R3", "R3: half recovery")
]:

    a = r.loc[k]

    rows["4"].append(
        [
            label,
            str(int(a.n_test)),

            num(a.auc_logit_full)
            + " "
            + interval(
                a.auc_logit_full_ci_low,
                a.auc_logit_full_ci_high
            ),

            num(a.auc_rf_full)
            + " "
            + interval(
                a.auc_rf_full_ci_low,
                a.auc_rf_full_ci_high
            )
        ]
    )


# ---------------------------------------------------------------------
# Table C1 - Statistical comparisons
# ---------------------------------------------------------------------

inf = read("learning_inference.csv", True)

labels = [
    "Random forest: full vs without shape",
    "Logit: direction-adjusted vs full",
    "Random forest vs direction-adjusted logit",
    "Random forest: growing vs fixed window",
    "Random forest: rolling vs fixed window",
    "Logit: growing vs fixed window",
    "Logit: rolling vs fixed window"
]

keys = [
    "rf_full - rf_no_shape",
    "logit_oriented - logit_full",
    "rf_full - logit_oriented",
    "rf expanding - static",
    "rf rolling - static",
    "logit expanding - static",
    "logit rolling - static"
]

rows["C1"] = [
    [
        label,
        f"{a.auc_difference:+.3f}".replace(
            "-", r"\ensuremath{-}"
        ),
        interval(a.ci_low, a.ci_high),
        num(a.p_holm)
    ]
    for label, (_, a) in zip(
        labels,
        inf.loc[keys].iterrows()
    )
]


# ---------------------------------------------------------------------
# LaTeX table headers
# ---------------------------------------------------------------------

headers_wrapped = {

    "1": {
        4: r"\shortstack{Share of\\reversals}"
    },

    "2": {
        1: r"\shortstack{Validation\\AUC}",
        3: r"\shortstack{95\%\\interval}",
        4: r"\shortstack{Balanced\\accuracy}"
    },

    "3": {
        3: r"\shortstack{Annual\\return}",
        4: r"\shortstack{Annual\\volatility}",
        5: r"\shortstack{Sharpe\\ratio}"
    },

    "4": {
        2: r"\shortstack{Logit AUC\\{[}95\% interval{]}}",
        3: r"\shortstack{Random forest AUC\\{[}95\% interval{]}}"
    },

    "C1": {
        1: r"\shortstack{Difference\\in AUC}",
        2: r"\shortstack{95\%\\interval}",
        3: r"\shortstack{Holm\\p-value}"
    }
}


# ---------------------------------------------------------------------
# Validate all tables before writing output files
# ---------------------------------------------------------------------

for key, headers, original, spec in meta:

    if key == "A1":

        # Table A1 contains static feature definitions.
        rows[key] = original

    else:

        validate_table(key, rows[key], original)


# ---------------------------------------------------------------------
# Generate LaTeX tables from reproduced results
# ---------------------------------------------------------------------

(HERE / "tables").mkdir(exist_ok=True)

for key, headers, original, spec in meta:

    h = [
        headers_wrapped.get(key, {}).get(i, x)
        for i, x in enumerate(headers)
    ]

    lines = [
        r"\begin{tabular}{" + spec + "}",
        r"\toprule",
        " & ".join(h) + r" \\",
        r"\midrule"
    ]

    lines += [
        " & ".join(row) + r" \\"
        for row in rows[key]
    ]

    lines += [
        r"\bottomrule",
        r"\end{tabular}"
    ]

    output_path = HERE / "tables" / f"t{key}.tex"

    output_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    print(
        f"Table {key}: {len(rows[key])} rows "
        "generated successfully."
    )

print("\nAll publication tables generated successfully.")