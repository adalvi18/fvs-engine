"""
Utilities — pg_buffercache Live Monitor
========================================
Standalone diagnostic tool to watch the buffer pool in real time
while queries are running. Run this in a second terminal alongside
any benchmark phase.

Usage
─────
  python utils/buffer_monitor.py --interval 1.0 --table pathvqa

Output (refreshed every --interval seconds):
  timestamp | table_pages_in_buf | dirty_pages | total_buf_pages | usage_counts
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

try:
    import psycopg2
except ImportError:
    sys.exit("❌  pip install psycopg2-binary")


def get_connection():
    return psycopg2.connect(**config.DB_CONFIG)


def snapshot(cur, table: str) -> dict:
    """Take one snapshot of pg_buffercache for `table`."""
    # Table-specific stats
    cur.execute("""
        SELECT
            COUNT(*)                                    AS table_pages,
            SUM(CASE WHEN bc.isdirty THEN 1 ELSE 0 END) AS dirty_pages,
            AVG(bc.usagecount)                          AS avg_usage
        FROM pg_buffercache bc
        JOIN pg_class pc ON bc.relfilenode = pc.relfilenode
        WHERE pc.relname = %s
    """, (table,))
    row = cur.fetchone()
    table_pages  = int(row[0] or 0)
    dirty_pages  = int(row[1] or 0)
    avg_usage    = float(row[2] or 0)

    # Total buffer pool occupancy
    cur.execute("SELECT COUNT(*) FROM pg_buffercache WHERE relfilenode IS NOT NULL")
    total_pages = int(cur.fetchone()[0])

    return {
        "ts":          datetime.now().strftime("%H:%M:%S.%f")[:-3],
        "table_pages": table_pages,
        "dirty_pages": dirty_pages,
        "avg_usage":   round(avg_usage, 2),
        "total_pages": total_pages,
        "pct_pool":    round(table_pages / max(total_pages, 1) * 100, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Live pg_buffercache monitor")
    parser.add_argument("--interval", type=float, default=1.0,
                        help="Refresh interval in seconds (default: 1.0)")
    parser.add_argument("--table",    type=str,   default=config.TABLE_NAME)
    args = parser.parse_args()

    print(f"\n  FVS Engine — Buffer Monitor  (table={args.table}, interval={args.interval}s)")
    print(f"  {'Time':12s} {'Table Pages':12s} {'Dirty':8s} {'Avg Usage':10s} {'% Pool':8s} {'Total Buf':10s}")
    print(f"  {'-'*65}")

    try:
        conn = get_connection()
        conn.autocommit = True
        with conn.cursor() as cur:
            while True:
                s = snapshot(cur, args.table)
                print(
                    f"  {s['ts']:12s} "
                    f"{s['table_pages']:12d} "
                    f"{s['dirty_pages']:8d} "
                    f"{s['avg_usage']:10.2f} "
                    f"{s['pct_pool']:7.1f}% "
                    f"{s['total_pages']:10d}"
                )
                time.sleep(args.interval)
    except KeyboardInterrupt:
        print(f"\n  Stopped.\n")
    finally:
        try:
            conn.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()

