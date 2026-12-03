# Capstone reports

## Quarter 1 report

From the repository root, build the report with XeLaTeX and BibTeX via `latexmk`.

```sh
latexmk -cd -xelatex -interaction=nonstopmode -halt-on-error report/q1_report/q1_report.tex
```

The PDF appears at `report/q1_report/q1_report.pdf`. The LaTeX source uses the course template and includes sample outputs from the saved benchmarks. To regenerate the speed and quality chart from the two Q4 results CSVs, run `python3 scripts/plot-report-q4.py` with the repository's evaluation dependencies installed.

## Quarter 2 proposal and schedule

The written proposal uses the course template. Build the proposal and schedule separately from the repository root.

```sh
latexmk -cd -xelatex -interaction=nonstopmode -halt-on-error report/q2_proposal/q2_proposal.tex
latexmk -cd -xelatex -interaction=nonstopmode -halt-on-error report/q2_proposal/q2_schedule.tex
```

Submit `q2_proposal.pdf` and `q2_schedule.pdf` as separate group documents. For Overleaf, upload the proposal's `q2_proposal.tex`, `reference.bib`, and `style/` directory, then select XeLaTeX. The [elevator pitch notes](q2_proposal/elevator_pitch.md) are for individual spoken practice and recordings.
