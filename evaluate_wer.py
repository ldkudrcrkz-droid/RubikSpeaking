"""
Standalone WER & Command Accuracy Evaluator for COMP6822001 Technical Report.
Usage:
    python evaluate_wer.py sample_eval.csv
"""
from __future__ import annotations
import csv
import sys
from pathlib import Path
from app.parser import normalize_words, parse_tokens


def levenshtein_ops(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Returns (substitutions, deletions, insertions)."""
    n, m = len(ref), len(hyp)
    dp = [[(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                sub = dp[i - 1][j - 1]
                delete = dp[i - 1][j]
                ins = dp[i][j - 1]
                best = min(
                    (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                    (delete[0] + 1, delete[1], delete[2] + 1, delete[3]),
                    (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
                    key=lambda x: x[0],
                )
                dp[i][j] = best
    _, s, d, ins = dp[n][m]
    return s, d, ins


def evaluate_csv(csv_path: Path) -> None:
    total_s = total_d = total_i = total_n = 0
    cmd_exact = 0
    rows = 0

    print("| Reference | System Output | S | D | I | WER | Moves Match |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")

    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ref_words = normalize_words(row["reference"])
            hyp_words = normalize_words(row["hypothesis"])
            s, d, ins = levenshtein_ops(ref_words, hyp_words)
            n = max(len(ref_words), 1)
            wer = (s + d + ins) / n

            ref_moves, ref_cmds = parse_tokens(ref_words)
            hyp_moves, hyp_cmds = parse_tokens(hyp_words)
            match = (ref_moves == hyp_moves and ref_cmds == hyp_cmds)

            total_s += s
            total_d += d
            total_i += ins
            total_n += len(ref_words)
            cmd_exact += int(match)
            rows += 1

            print(f"| {row['reference']} | {row['hypothesis']} | {s} | {d} | {ins} | {wer:.2%} | {'Yes' if match else 'No'} |")

    overall_wer = (total_s + total_d + total_i) / max(total_n, 1)
    cmd_acc = cmd_exact / max(rows, 1)
    print(f"\nOverall WER: {overall_wer:.2%} (S={total_s}, D={total_d}, I={total_i}, N={total_n})")
    print(f"Command Exact-Match Accuracy: {cmd_acc:.2%} ({cmd_exact}/{rows})")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/sample_eval.csv")
    evaluate_csv(target)
