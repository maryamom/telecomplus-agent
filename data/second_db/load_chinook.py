"""Load the Chinook sample database (music store) into its own Postgres database.

Usage: `uv run python -m data.second_db.load_chinook`

The dump `Chinook_PostgreSql.sql` comes from the public Chinook project (see its header for the
licence). Its own DROP/CREATE DATABASE and `\\c` lines are removed: this loader creates the
database from the settings connection, so the credentials and port stay those of `DATABASE_URL`.
The load is idempotent: the database is dropped and recreated. The `agent_ro` role gets SELECT only.
"""

import re
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from common.settings import get_settings
from data.load_postgres import read_only_role_sql, role_from_url

DUMP_PATH = Path(__file__).parent / "Chinook_PostgreSql.sql"
DATABASE_NAME = "chinook"

_DATABASE_STATEMENTS = re.compile(
    r"^\s*(DROP DATABASE[^;]*;|CREATE DATABASE[^;]*;|\\c[^\n]*)\s*$", re.IGNORECASE | re.MULTILINE
)


_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)


def strip_database_statements(script: str) -> str:
    """Remove comments and statements that create, drop or switch databases.

    Comments go first: the dump's banners hold `/*` sequences that Postgres reads as nested.
    """
    return _DATABASE_STATEMENTS.sub("", _BLOCK_COMMENT.sub("", script))


def url_for_database(url: str, database: str) -> str:
    """The same connection URL, pointing at another database."""
    return make_conninfo(url, dbname=database)


def load_chinook(admin_url: str, ro_url: str, dump_path: Path = DUMP_PATH) -> dict[str, int]:
    """Recreate the `chinook` database from the dump. Returns row counts per table."""
    script = strip_database_statements(dump_path.read_text(encoding="utf-8"))
    user, password = role_from_url(ro_url)
    with psycopg.connect(admin_url, autocommit=True) as admin:
        admin.execute(
            sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(DATABASE_NAME))
        )
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(DATABASE_NAME)))
    with psycopg.connect(url_for_database(admin_url, DATABASE_NAME)) as conn:
        conn.execute(script.encode())  # no parameters: several statements in one call
        for statement in read_only_role_sql(user, password, DATABASE_NAME):
            conn.execute(statement)
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' ORDER BY table_name"
            )
        ]
        return {name: _count(conn, name) for name in tables}


def _count(conn: psycopg.Connection, table: str) -> int:
    row = conn.execute(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table))).fetchone()
    assert row is not None
    return int(row[0])


def chinook_ro_url(ro_url: str) -> str:
    """Read-only URL of the Chinook database (same role as the main database)."""
    return url_for_database(ro_url, DATABASE_NAME)


def main() -> None:
    settings = get_settings()
    counts = load_chinook(settings.database_url, settings.database_url_ro)
    for name, count in counts.items():
        print(f"{name}: {count} rows")
    print(
        "read-only URL database:",
        conninfo_to_dict(chinook_ro_url(settings.database_url_ro))["dbname"],
    )


if __name__ == "__main__":
    main()
