"""Download a dated market-data snapshot with machine-readable provenance."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default="OR.PA")
    parser.add_argument("--start", default="2000-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--output", type=Path, default=Path("data/01_raw/loreal.csv"))
    args = parser.parse_args()
    data = yf.download(args.ticker, start=args.start, end=args.end, auto_adjust=True, progress=False)
    if data.empty:
        raise RuntimeError("provider returned no rows")
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    output = close.rename("LOREAL").reset_index().rename(columns={"Date": "Dates"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    provenance = {
        "provider": "Yahoo Finance via yfinance",
        "ticker": args.ticker, "start": args.start, "end": args.end,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": len(output), "sha256": digest,
        "purpose": "portfolio research; verify provider terms before redistribution",
    }
    args.output.with_name("market_provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
