from __future__ import annotations

from pathlib import Path
from time import perf_counter

import typer
from rich.console import Console

from dacon_qwen35.io import validate_submission as validate_submission_file
from dacon_qwen35.io import write_audit, write_submission
from dacon_qwen35.records import read_competition_rows

app = typer.Typer(no_args_is_help=True)
console = Console()


@app.command()
def validate_data(data_dir: Path) -> None:
    rows = read_competition_rows(data_dir)
    console.print(f"OK: loaded {len(rows)} rows from {data_dir / 'test.csv'}")


@app.command()
def validate_submission(test_csv: Path, submission: Path) -> None:
    validate_submission_file(test_csv, submission)
    console.print(f"OK: valid submission {submission}")


@app.command()
def infer(
    data_dir: Path,
    model_path: Path,
    out: Path,
    audit_out: Path,
    limit: int | None = None,
    device: str = "cuda",
    dtype: str = "bf16",
    max_new_tokens: int = 32,
) -> None:
    from dacon_qwen35.runner import QwenRunner

    rows = read_competition_rows(data_dir, limit=limit)
    start = perf_counter()
    runner = QwenRunner.load(
        model_path,
        device=device,
        dtype=dtype,
        max_new_tokens=max_new_tokens,
    )
    predictions = [runner.predict(row) for row in rows]
    write_submission(out, predictions)
    write_audit(audit_out, predictions)
    total_seconds = perf_counter() - start
    _print_summary(total_seconds, len(predictions), out, audit_out)


@app.command()
def benchmark(
    data_dir: Path,
    model_path: Path,
    out: Path,
    audit_out: Path,
    limit: int = 200,
    device: str = "cuda",
    dtype: str = "bf16",
    max_new_tokens: int = 32,
) -> None:
    infer(
        data_dir=data_dir,
        model_path=model_path,
        out=out,
        audit_out=audit_out,
        limit=limit,
        device=device,
        dtype=dtype,
        max_new_tokens=max_new_tokens,
    )


def _print_summary(total_seconds: float, count: int, out: Path, audit_out: Path) -> None:
    samples_per_second = count / total_seconds if total_seconds > 0 else 0.0
    console.print(f"rows: {count}")
    console.print(f"seconds: {total_seconds:.3f}")
    console.print(f"samples/sec: {samples_per_second:.4f}")
    console.print(f"submission: {out}")
    console.print(f"audit: {audit_out}")
