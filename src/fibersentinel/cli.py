"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import __version__
from .analysis import AnalysisConfig, AnalysisResult, analyze
from .io import load_instrument, load_trace
from .monitor import compare
from .sor import SorError, trace_to_sor, write_sor
from .twin import Link, simulate


def format_report(r: AnalysisResult) -> str:
    def f(v, spec):
        return "-" if v is None else format(v, spec)

    out = [f"{'#':>2}  {'type':<20}{'position m':>12}{'loss dB':>9}{'refl dB':>9}  flags"]
    for e in r.events:
        out.append(f"{e.index:>2}  {e.kind.value:<20}{e.position_m:>12.1f}{f(e.loss_db, '9.3f'):>9}"
                   f"{f(e.reflectance_db, '9.1f'):>9}  {','.join(e.flags)}")
    out.append(f"length {f(r.end_position_m, '.1f')} m | total loss {f(r.total_loss_db, '.2f')} dB | "
               f"attenuation {f(r.attenuation_db_km, '.3f')} dB/km | ORL {f(r.orl_db, '.1f')} dB")
    out += [f"warning: {w}" for w in r.warnings]
    return "\n".join(out)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fibersentinel", description="OTDR digital twin and fault diagnostics")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate", help="simulate a route TOML into a SOR file")
    s.add_argument("route")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--cut", type=float, help="break the fibre at this distance [m]")
    a = sub.add_parser("analyze", help="analyse a SOR file")
    a.add_argument("sor")
    a.add_argument("--json", action="store_true")
    a.add_argument("--loss-threshold", type=float, default=0.05)
    m = sub.add_parser("monitor", help="compare a trace with a baseline (exit 2 on alarms)")
    m.add_argument("baseline")
    m.add_argument("current")
    m.add_argument("--json", action="store_true")
    b = sub.add_parser("bench", help="Monte-Carlo accuracy benchmark")
    b.add_argument("--trials", type=int, default=50)
    b.add_argument("--seed", type=int, default=0)
    w = sub.add_parser("serve", help="start the web service")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8000)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.cmd == "simulate":
            link = Link.from_toml(args.route)
            if args.cut is not None:
                link = link.truncated(args.cut)
            res = simulate(link, load_instrument(args.route), np.random.default_rng(args.seed))
            write_sor(trace_to_sor(res.trace), args.output)
            print(f"wrote {args.output} ({res.trace.n} samples)")
        elif args.cmd == "analyze":
            cfg = AnalysisConfig(loss_threshold_db=args.loss_threshold)
            r = analyze(load_trace(args.sor), cfg)
            print(json.dumps(r.to_dict(), indent=2) if args.json else format_report(r))
        elif args.cmd == "monitor":
            alarms = compare(analyze(load_trace(args.baseline)), analyze(load_trace(args.current)))
            if args.json:
                print(json.dumps([x.to_dict() for x in alarms], indent=2))
            else:
                print("\n".join(f"{x.severity.upper():<9}{x.code:<15}{x.message}" for x in alarms) or "OK")
            return 2 if alarms else 0
        elif args.cmd == "bench":
            from .validate import run_benchmark

            print(json.dumps(run_benchmark(args.trials, args.seed), indent=2))
        else:
            from .web import serve

            serve(args.host, args.port)
    except (OSError, ValueError, TypeError, KeyError, SorError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
