"""Generate a PDF report for the phase1 mouse bot experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


PAGE_WIDTH = 595
PAGE_HEIGHT = 842
LEFT = 54
TOP = 790
LINE_HEIGHT = 15


def pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def wrap(text: str, width: int = 88) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines or [""]


def add_text(lines: list[str], text: str = "", style: str = "body") -> None:
    if style == "title":
        lines.append(f"TITLE:{text}")
    elif style == "heading":
        lines.append(f"HEADING:{text}")
    else:
        lines.extend(wrap(text))


def format_metrics(report: dict, name: str, train_count: int, test_count: int) -> list[str]:
    metrics = report["metrics"]
    matrix = metrics["confusion_matrix"]
    bot_label = metrics.get("bot_label", "moderate_bot")
    lines: list[str] = []
    add_text(lines, name, "heading")
    add_text(lines, f"Official split: {train_count} training sessions and {test_count} test sessions; 15 humans and 15 {bot_label} sessions in the test set.")
    add_text(lines, "Accuracy: {:.4f}    Precision: {:.4f}    Recall: {:.4f}".format(metrics["accuracy"], metrics["precision"], metrics["recall"]))
    add_text(lines, "F1: {:.4f}    ROC-AUC: {:.4f}".format(metrics["f1"], metrics["roc_auc"]))
    add_text(lines, f"Confusion matrix, rows actual and columns predicted [human, bot]: {matrix[0]} / {matrix[1]}")
    add_text(lines, f"Evaluated sessions: {metrics['evaluated_sessions']}; skipped: {metrics['skipped_sessions']}")
    return lines


def build_report(root: Path) -> list[str]:
    moderate_path = root / "runs" / "phase1_humans_vs_moderate_bots" / "model" / "test_metrics.json"
    advanced_path = root / "runs" / "phase1_humans_vs_advanced_bots" / "model" / "test_metrics.json"
    moderate = json.loads(moderate_path.read_text(encoding="utf-8"))
    advanced = json.loads(advanced_path.read_text(encoding="utf-8"))

    lines: list[str] = []
    add_text(lines, "Mouse Bot Detection - Phase1 Experiment Report", "title")
    add_text(lines, "Human versus moderate-bot and advanced-bot Transformer classification", "body")
    add_text(lines, "Executive summary", "heading")
    add_text(lines, "The existing feature-based encoder-only Transformer was trained and evaluated using the official phase1 train/test annotation lists. Both experiments achieved perfect session-level results on their untouched 30-session test sets.")
    add_text(lines, "This is a strong result for this dataset, but the sample is small. It should not yet be interpreted as proof of broad real-world generalization.")

    add_text(lines, "Dataset and integrity", "heading")
    add_text(lines, "Each experiment used 70 training sessions and 30 held-out test sessions, balanced as 35/35 for training and 15/15 for testing. The staged manifests reported zero train/test ID overlap, zero missing source sessions, and zero skipped test sessions.")
    add_text(lines, "The nested source files were staged into flat human and bot directories because the existing trainer reads non-recursive JSON directories. Test sessions were never passed to the trainer.")

    lines.extend(format_metrics(moderate, "Experiment 1: Human versus moderate bot", 70, 30))
    lines.extend(format_metrics(advanced, "Experiment 2: Human versus advanced bot", 70, 30))

    add_text(lines, "Model and training protocol", "heading")
    add_text(lines, "The same model and settings were used for both runs: d_model 64, 4 attention heads, 4 Transformer layers, feed-forward dimension 256, dropout 0.1, batch size 32, learning rate 0.0003, 20 epochs, window length 128, stride 64, session normalization, and seed 0.")
    add_text(lines, "The trainer split the 70 official training sessions into 56 internal training sessions and 14 internal validation sessions before windowing. Normalization statistics were fitted on the internal training sessions only.")
    add_text(lines, "The evaluator loaded checkpoint normalization statistics and aggregated window probabilities into one mean P(bot) per session before applying the 0.5 decision threshold.")

    add_text(lines, "Observations and limitations", "heading")
    add_text(lines, "Both classes are extremely separated under the current feature representation. The moderate-bot test probabilities ranged from approximately 0.0037 to 0.0276 for humans and 0.9311 to 0.9968 for bots. The advanced-bot ranges were approximately 0.0023 to 0.0043 for humans and 0.9770 to 0.9987 for bots.")
    add_text(lines, "Possible explanations include genuine behavioral differences and dataset-specific artifacts such as timing, trajectory length, event counts, movement efficiency, or collection conditions. The current sample size is small, so confidence intervals would be wide despite the perfect point estimates.")
    add_text(lines, "The most informative next experiment is cross-testing: train on moderate bots and evaluate on advanced bots, then reverse the direction. This tests whether the learned bot representation transfers across bot families.")

    add_text(lines, "Artifacts", "heading")
    add_text(lines, "Moderate-bot checkpoint: runs/phase1_humans_vs_moderate_bots/model/best_model.pt")
    add_text(lines, "Moderate-bot test report: runs/phase1_humans_vs_moderate_bots/model/test_metrics.json")
    add_text(lines, "Advanced-bot checkpoint: runs/phase1_humans_vs_advanced_bots/model/best_model.pt")
    add_text(lines, "Advanced-bot test report: runs/phase1_humans_vs_advanced_bots/model/test_metrics.json")
    add_text(lines, "Evaluation implementation: scripts/evaluate_phase1_split.py")
    return lines


def make_page(lines: list[str]) -> bytes:
    commands = ["BT", "/F1 10 Tf", f"{LEFT} {TOP} Td"]
    first = True
    for line in lines:
        if line.startswith("TITLE:"):
            text = line[6:]
            commands.append("/F2 18 Tf")
            if not first:
                commands.append(f"0 -{LINE_HEIGHT} Td")
            commands.append(f"({pdf_escape(text)}) Tj")
            commands.append("/F1 10 Tf")
        elif line.startswith("HEADING:"):
            text = line[8:]
            commands.append("/F2 13 Tf")
            commands.append(f"0 -{LINE_HEIGHT + 5} Td")
            commands.append(f"({pdf_escape(text)}) Tj")
            commands.append("/F1 10 Tf")
        else:
            commands.append(f"0 -{LINE_HEIGHT} Td")
            commands.append(f"({pdf_escape(line)}) Tj")
        first = False
    commands.append("ET")
    return "\n".join(commands).encode("ascii")


def write_pdf(path: Path, report_lines: list[str]) -> None:
    pages: list[list[str]] = []
    page: list[str] = []
    y = TOP
    for line in report_lines:
        decrement = LINE_HEIGHT + 5 if line.startswith("HEADING:") else LINE_HEIGHT
        if y - decrement < 55 and page:
            pages.append(page)
            page = []
            y = TOP
        page.append(line)
        y -= decrement
    if page:
        pages.append(page)

    objects: list[bytes] = []
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    page_ids = [5 + index * 2 for index in range(len(pages))]
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
    for page_lines in pages:
        stream = make_page(page_lines)
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_WIDTH} {PAGE_HEIGHT}] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {len(objects) + 1} 0 R >>".encode("ascii"))
        objects.append(b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream")

    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for number, obj in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode("ascii"))
        output.extend(obj)
        output.extend(b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))
    path.write_bytes(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_pdf(args.out, build_report(args.root.resolve()))
    print(f"Saved PDF report to {args.out}")


if __name__ == "__main__":
    main()