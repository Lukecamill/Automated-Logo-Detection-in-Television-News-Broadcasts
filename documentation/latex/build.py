"""Assemble the five Markdown contributions and typeset the technical report."""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORTS = HERE.parent / "reports"
BUILD = ROOT / "runs" / "latex"
OUTPUT = HERE.parent / "technical-report.pdf"
HEADINGS = (
    "Shared contribution", "Detector implementation",
    "Test results and analytics", "References and figures",
)
SHARED = {
    "yolo26": "annotation", "faster_rcnn": "annotation",
    "retinanet": "protocol", "rfdetr": "comparison", "ssd": "reproduction",
}


def sections(path):
    """Only level-two sections enter the report. Leave comments in the editable draft."""
    text = re.sub(r"<!--.*?-->", "", path.read_text(encoding="utf-8"), flags=re.S)
    parts = re.split(r"^## (.+?)\s*$", text, flags=re.M)
    if tuple(parts[1::2]) != HEADINGS:
        raise ValueError(f"{path.name} must contain these ## headings in order: {HEADINGS}")
    return [body.strip() for body in parts[2::2]]


def program(name):
    command = shutil.which(name)
    if not command:
        portable = ROOT / "runs" / "report-tools" / (name + ".exe")
        if not portable.is_file():
            raise SystemExit(f"Install {name} and add it to PATH (see documentation/pipeline.md#technical-report).")
        command = str(portable)
    return command


def convert(text):
    # Repository links need a public destination once the PDF leaves the checkout.
    link = "https://github.com/Lukecamill/Automated-Logo-Detection-in-Television-News-Broadcasts/blob/main/"
    for prefix, destination in (("../../", ""), ("../", "documentation/")):
        text = re.sub(r"(?<!!)(\[[^\]\n]*\]\()" + re.escape(prefix),
                      lambda m: m[1] + link + destination, text)
    return subprocess.run(
        [program("pandoc"), "--from=gfm-raw_html+implicit_figures-gfm_auto_identifiers",
         "--to=latex", "--wrap=none",
         "--syntax-highlighting=none", "--shift-heading-level-by=1"],
        input=text, stdout=subprocess.PIPE, encoding="utf-8", cwd=HERE, check=True,
    ).stdout


def prepare():
    models = json.loads((ROOT / "configs/detectors.json").read_bytes())
    grouped = {part: [] for part in (*SHARED.values(), "implementations", "analytics", "resources")}
    for key, model in models.items():
        name = model["owner"]
        path = REPORTS / (name.replace(" ", "_") + ".md")
        targets = [SHARED[key], "implementations", "analytics", "resources"]
        for target, body in zip(targets, sections(path), strict=True):
            # The final comparison belongs to the group section. Leave provisional
            # comparisons in the editable contributions only.
            if target == "analytics":
                body = re.sub(r"(?m)^\*\*Provisional comparison\.\*\*[^\n]*", "", body).strip()
            if body:
                title = name
                if target in {"implementations", "analytics"}:
                    title = model["architecture"] + " · " + name
                grouped[target].append(f"## {title}\n\n{body}")
    BUILD.mkdir(parents=True, exist_ok=True)
    for part, blocks in grouped.items():
        fragment = convert("\n\n".join(blocks)) if blocks else ""
        (BUILD / f"{part}.tex").write_text(fragment, encoding="utf-8", newline="\n")


def build(prepare_only=False):
    prepare()
    if prepare_only:
        print(BUILD)
        return
    subprocess.run([program("tectonic"), "--untrusted", "--keep-logs",
                    "--outdir", str(BUILD), "main.tex"], cwd=HERE, check=True)
    log = (BUILD / "main.log").read_text(encoding="utf-8", errors="replace")
    pages = re.search(r"Output written on .*? \((\d+) pages?,", log)
    if not pages:
        raise SystemExit("Could not verify the page count. Review runs/latex/main.log.")
    print(f"{pages[1]} pages (limit 20)")
    if int(pages[1]) > 20:
        raise SystemExit("Over the page limit. Review runs/latex/main.pdf.")
    (BUILD / "main.pdf").replace(OUTPUT)
    print(OUTPUT.relative_to(ROOT))


def snapshot():
    """Track only source files so writing the PDF cannot retrigger a build."""
    files = [ROOT / "configs/detectors.json", *REPORTS.glob("*.md")]
    for pattern in ("*.tex", "*.bib", "*.sty", "*.cls"):
        files.extend(HERE.rglob(pattern))
    return {path: path.stat().st_mtime_ns for path in files}


@contextmanager
def watch_lock():
    """Release the lock automatically on exit, including a terminated editor task."""
    BUILD.mkdir(parents=True, exist_ok=True)
    with (BUILD / "watch.lock").open("a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit(f"Cannot start a second report watcher: {exc}") from exc
        yield


def watch():
    previous = None
    print("Watching LaTeX and report contributions. Press Ctrl+C to stop.", flush=True)
    while True:
        try:
            current = snapshot()
            if current != previous and previous is not None:
                time.sleep(0.7)
                if current != snapshot():
                    continue
            if current != previous:
                # Remember the inputs before compiling to catch edits during a build.
                previous = current
                print(time.strftime("%H:%M:%S"), "Building report...", flush=True)
                build()
                print("Report updated.", flush=True)
        except (OSError, ValueError, subprocess.CalledProcessError, SystemExit) as exc:
            print(f"Build failed: {exc}. Keeping the previous PDF.", file=sys.stderr, flush=True)
        time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Generate the LaTeX fragments only")
    mode.add_argument("--watch", action="store_true", help="Rebuild on saved report changes")
    args = parser.parse_args()
    if args.watch:
        try:
            with watch_lock():
                watch()
        except KeyboardInterrupt:
            pass
    else:
        build(args.prepare_only)


if __name__ == "__main__":
    main()
