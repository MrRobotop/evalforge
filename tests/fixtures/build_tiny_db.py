"""Build tests/fixtures/tiny.sqlite.

Run with: ``uv run python tests/fixtures/build_tiny_db.py``

The output is committed to git so tests run offline. Re-run only when the
schema or row data needs to change. Keep the resulting binary < 32 KB.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

OUT = Path(__file__).parent / "tiny.sqlite"


def main() -> None:
    if OUT.exists():
        OUT.unlink()
    con = sqlite3.connect(OUT)
    con.executescript(
        """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            age INTEGER
        );
        CREATE TABLE products (
            sku TEXT PRIMARY KEY,
            label TEXT,
            price REAL
        );
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            sku TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id),
            FOREIGN KEY (sku) REFERENCES products (sku)
        );

        INSERT INTO users (id, name, age) VALUES
            (1, 'Ada', 36),
            (2, 'Bo', 41),
            (3, 'Cy', 22);

        INSERT INTO products (sku, label, price) VALUES
            ('A1', 'Widget', 9.99),
            ('A2', 'Gadget', 19.50),
            ('B1', 'Gizmo', 4.25);

        INSERT INTO orders (id, user_id, sku) VALUES
            (1, 1, 'A1'),
            (2, 1, 'B1'),
            (3, 2, 'A2');
        """
    )
    con.commit()
    con.close()
    size = OUT.stat().st_size
    print(f"Wrote {OUT} ({size} bytes)")
    if size > 32 * 1024:
        raise SystemExit(f"tiny.sqlite is too large ({size} bytes); investigate")


if __name__ == "__main__":
    main()
