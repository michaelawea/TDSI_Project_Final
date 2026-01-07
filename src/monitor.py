import argparse
import csv
import io
import os
import time
from typing import Dict, List, Optional


def _parse_number(v: str):
    if v is None:
        return None
    s = str(v).strip()
    if s == "":
        return None
    try:
        if any(c in s for c in [".", "e", "E"]):
            return float(s)
        return int(s)
    except Exception:
        try:
            return float(s)
        except Exception:
            return s


def read_metrics_rows(csv_path: str, max_rows: Optional[int] = None) -> List[Dict]:
    if not csv_path or not os.path.exists(csv_path):
        return []
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    if len(lines) < 2:
        return []

    # training is appending; tolerate last partial line
    for drop_last in (0, 1, 2):
        use_lines = lines if drop_last == 0 else lines[:-drop_last]
        if len(use_lines) < 2:
            continue
        text = "\n".join(use_lines) + "\n"
        try:
            reader = csv.DictReader(io.StringIO(text))
            rows = [{k: _parse_number(v) for k, v in row.items()} for row in reader]
            if max_rows is not None and max_rows > 0:
                rows = rows[-max_rows:]
            return rows
        except Exception:
            continue
    return []


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.6f}"
    return str(v)


def _clear():
    # ANSI clear screen + move cursor home
    print("\033[2J\033[H", end="")


def parse_args():
    p = argparse.ArgumentParser(description="CLI monitor for src_KAN training_log.csv")
    p.add_argument("--out_dir", type=str, default="experiments/KAN", help="Training output dir containing training_log.csv")
    p.add_argument("--log_path", type=str, default="", help="Explicit path to training_log.csv")
    p.add_argument("--refresh", type=float, default=2.0, help="Refresh interval seconds")
    p.add_argument("--max_rows", type=int, default=2000, help="Keep last N rows in memory")
    p.add_argument("--no_clear", action="store_true", help="Do not clear screen; print updates line-by-line")
    return p.parse_args()


def main():
    args = parse_args()
    log_path = args.log_path or os.path.join(args.out_dir, "training_log.csv")
    ckpt_dir = os.path.join(args.out_dir, "checkpoints")

    last_mtime = None
    last_epoch = None
    while True:
        exists = os.path.exists(log_path)
        mtime = os.path.getmtime(log_path) if exists else None
        changed = mtime is not None and mtime != last_mtime

        rows = read_metrics_rows(log_path, max_rows=args.max_rows) if exists else []
        latest = rows[-1] if rows else None

        if args.no_clear:
            if latest and latest.get("epoch") != last_epoch:
                print(
                    f"epoch={_fmt(latest.get('epoch'))} "
                    f"train_loss={_fmt(latest.get('train_loss'))} train_dice={_fmt(latest.get('train_dice'))} "
                    f"val_loss={_fmt(latest.get('val_loss'))} val_dice={_fmt(latest.get('val_dice'))} "
                    f"time_min={_fmt(latest.get('time_min'))}"
                )
                last_epoch = latest.get("epoch")
        else:
            _clear()
            print("KAN monitor")
            print(f"log_path: {log_path}")
            print(f"rows: {len(rows)}  updated: {time.ctime(mtime) if mtime else '-'}")
            print(f"checkpoints: {ckpt_dir}")
            latest_ckpt = os.path.join(ckpt_dir, "latest.pth")
            best_ckpt = os.path.join(ckpt_dir, "best_model.pth")
            print(f"latest.pth: {'YES' if os.path.exists(latest_ckpt) else 'NO'}")
            print(f"best_model.pth: {'YES' if os.path.exists(best_ckpt) else 'NO'}")
            print("")
            if latest:
                print("latest metrics:")
                for k in ["epoch", "train_loss", "train_dice", "val_loss", "val_dice", "time_min"]:
                    print(f"  {k:10s}: {_fmt(latest.get(k))}")
            else:
                print("waiting for first metrics row...")

        last_mtime = mtime
        if not changed and not args.no_clear:
            # still refresh the screen timer/clock
            pass
        time.sleep(max(0.2, args.refresh))


if __name__ == "__main__":
    main()

