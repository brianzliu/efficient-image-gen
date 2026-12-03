# Capstone reports

## Quarter 1 report

From the repository root, build the report with XeLaTeX and BibTeX via `latexmk`.

```sh
latexmk -cd -xelatex -interaction=nonstopmode -halt-on-error report/q1_report/q1_report.tex
```

The PDF appears at `report/q1_report/q1_report.pdf`. The LaTeX source uses the course template and includes sample outputs from the saved benchmarks. To regenerate the speed and quality chart from the two Q4 results CSVs, run `python3 scripts/plot-report-q4.py` with the repository's evaluation dependencies installed.
