# Automated Logo Detection in Television News Broadcasts

**ARI3129 · Group 9 · Technical report**

[Project brief](ARI3129-project-brief.pdf) · [LaTeX source](latex/main.tex) · [Separate AI journal](ai-journal.md) · [Experiment protocol](pipeline.md)

## Contributions

| Author | Editable Markdown | Shared section |
| --- | --- | --- |
| Luke Camilleri | [YOLO26n](reports/Luke_Camilleri.md) | Annotation and grouped split |
| Kurt Abela | [Faster R-CNN](reports/Kurt_Abela.md) | Exploratory data analysis |
| Nathan Vella | [RetinaNet](reports/Nathan_Vella.md) | Evaluation protocol |
| Tristin Bezzina | [RF-DETR](reports/Tristin_Bezzina.md) | Comparison |
| Jake Desira | [SSD](reports/Jake_Desira.md) | Reproducibility |

Each author edits one Markdown file. Keep the four `##` headings, write below the relevant heading outside the `<!-- ... -->` comments and use `###` for any subheadings. The comments hold the writing prompts and an example table. The build omits empty sections and adds the contributor's name to each filled section. Links to files in the repository use paths relative to the draft, such as `[validation](../../results/yolo26/validation_benchmarks.csv)`. For a numbered figure use an image on its own line with a descriptive caption, for example `![Logo centres across the grouped export](../../results/eda/size-position.png)`.

## Report structure

The shared text and numbered references live in [latex/sections/](latex/sections/). The [build script](latex/build.py) assembles the author sections at the corresponding places in the report.

| Section | Included contributions |
| --- | --- |
| 1. [Introduction](latex/sections/introduction.tex) | Scope and research questions |
| 2. [Background](latex/sections/background.tex) | Detector families and localisation |
| 3. [Exploratory data analysis and annotation](latex/sections/data.tex) | Luke and Kurt's shared contributions |
| 4. [Implementation](latex/sections/implementation.tex) | Jake's shared contribution and each detector implementation |
| 5. [Evaluation and comparison](latex/sections/evaluation.tex) | Nathan's protocol, each detector's test analytics and Tristin's comparison |
| 6. [Concluding remarks](latex/sections/conclusions.tex) | Findings and limitations |
| 7. [References and resources](latex/sections/references.tex) | Cited sources and each author's references and figures |

## Build the PDF

Use Python 3.12 with [Pandoc](https://pandoc.org/installing.html) and [Tectonic](https://tectonic-typesetting.github.io/book/latest/getting-started/install.html) on the system path. The tested versions are Pandoc 3.15 and Tectonic 0.17.0. Tectonic downloads missing TeX packages on first use. The figures come from [the saved EDA outputs](../results/eda/). Building the report requires no model training.

```sh
python documentation/latex/build.py
```

The assembled PDF is `output/pdf/technical-report.pdf`. The 20-page limit includes references. The build keeps intermediate files under `documentation/latex/build/` and checks the page count before copying the PDF. Use `--prepare-only` to regenerate the Markdown fragments for a separate TeX run. Edit the sources above, since each build replaces the generated files. The [AI journal](ai-journal.md) has its own 10-page limit and is excluded from this PDF.
