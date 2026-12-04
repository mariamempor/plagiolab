from __future__ import annotations

import argparse
import json
import sys

from .engine import analyze_files, write_report


def main() -> None:
    parser = argparse.ArgumentParser(prog="plagiolab", description="Compara documento suspeito com fontes de referência locais.")
    sub = parser.add_subparsers(dest="command", required=True)
    analyze = sub.add_parser("analyze", help="executa uma análise e grava um relatório JSON")
    analyze.add_argument("suspect", help="arquivo suspeito (.pdf, .docx ou .txt)")
    analyze.add_argument("--reference", action="append", required=True, help="fonte de referência; repetir para várias fontes")
    analyze.add_argument("--output", default="plagiolab-report.json", help="caminho de saída do JSON")
    analyze.add_argument("--semantic", action="store_true", help="ativa embeddings multilíngues opcionais")
    args = parser.parse_args()
    try:
        report = analyze_files(args.suspect, args.reference, semantic=args.semantic)
        write_report(report, args.output)
    except Exception as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        raise SystemExit(2)
    print(json.dumps({"output": args.output, "risk_score": report["global_risk_score"], "risk_class": report["risk_class"], "calibrated_probability": report["calibrated_plagiarism_probability"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

