"""Export complete measured tables for inclusion in the LaTeX report."""

import csv
from pathlib import Path


def number(value, digits=5):
    """Format a measured number with a Russian decimal comma."""
    return f"{float(value):.{digits}f}".replace(".", "{,}")


def parameter(value):
    """Render an unrestricted depth or a numeric setting."""
    if value == "":
        return "Без ограничения"
    numeric = float(value)
    return str(int(numeric)) if numeric.is_integer() else number(numeric, 2)


def table(rows, out):
    """Write all parameter values and emphasize the best validation mean."""
    best = min(float(row["val_rmsle"]) for row in rows)
    lines = [
        r"\begin{center}\small",
        r"\begin{tabular}{lrrrr}",
        r"\hline",
        r"Параметр & Обучение & Контроль & СКО & Время, с \\",
        r"\hline",
    ]
    for row in rows:
        quality = number(row["val_rmsle"])
        if float(row["val_rmsle"]) == best:
            quality = r"\textbf{" + quality + "}"
        cells = [
            parameter(row["value"]), number(row["train_rmsle"]), quality,
            number(row["val_rmsle_std"]),
            "$" + number(row["fit_seconds"], 2) + r"\pm" + number(row["fit_seconds_std"], 2) + "$",
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{center}"]
    out.write_text("\n".join(lines), encoding="utf-8")


def export_tables(out):
    """Regenerate report tables directly from the measured CSV files."""
    out = Path(out)
    macros = []
    for kind in ("rf", "gb"):
        with (out / f"{kind}.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for factor in dict.fromkeys(row["factor"] for row in rows):
            table([row for row in rows if row["factor"] == factor], out / f"{kind}_{factor}.tex")
        best = min(rows, key=lambda row: float(row["val_rmsle"]))
        for key, value in (("Best", number(best["val_rmsle"])), ("Time", number(best["fit_seconds"], 2)),
                           ("Count", parameter(best["count"])), ("Depth", parameter(best["max_depth"])),
                           ("Features", parameter(best["max_features"])),
                           ("Rate", parameter(best["learning_rate"]))):
            macros.append(chr(92) + "newcommand{" + chr(92) + kind.upper() + key + "}{" + value + "}")
    (out / "numbers.tex").write_text("\n".join(macros), encoding="utf-8")


if __name__ == "__main__":
    export_tables(Path("experiments/results"))
