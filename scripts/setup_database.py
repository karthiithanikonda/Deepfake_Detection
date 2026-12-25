"""Connect the app to a PostgreSQL server that is installed on this computer.

    python scripts/setup_database.py [--port 5432]

Asks for the password of the "postgres" user, creates the user "deepfake" and the database "deepfake_db",
creates the tables and writes the address to .env. The typed password is used once and never stored.
"""
import argparse
import getpass
import os
import re
import secrets
import subprocess
import sys
from pathlib import Path

import psycopg
from psycopg import sql

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
USER, DATABASE = "deepfake", "deepfake_db"
ADDRESS_LINE = re.compile(r"^DATABASE_URL=(.*)$", re.MULTILINE)


def current_address() -> str:
    text = ENV_FILE.read_text(encoding="utf-8-sig") if ENV_FILE.is_file() else ""
    found = ADDRESS_LINE.search(text)
    return found.group(1).strip() if found else ""


def works(address: str) -> bool:
    if not address.startswith("postgres"):
        return False
    try:
        psycopg.connect(address, connect_timeout=5).close()
        return True
    except psycopg.Error:
        return False


def connect_as_admin(port: int) -> psycopg.Connection:
    print('Type the password you chose for PostgreSQL. Nothing is shown while you type. Then press Enter.')
    for attempt in range(3):
        password = getpass.getpass("Password: ")
        try:
            return psycopg.connect(host="localhost", port=port, user="postgres", password=password,
                                   dbname="postgres", autocommit=True, connect_timeout=5)
        except psycopg.OperationalError as error:
            # The language of the server's message can differ, so the refusal is recognised by the reachable port.
            if "refused" in str(error) or "timeout" in str(error):
                sys.exit(f"No PostgreSQL server answers on port {port}. Install it or start its service, then try again.")
            print("That password was not accepted." if attempt < 2 else "", flush=True)
    sys.exit("The password was not accepted three times. Nothing was changed.")


def create_database(admin: psycopg.Connection, password: str) -> None:
    """Create the user and the database, or give the existing user a new password. No data is removed."""
    exists = admin.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (USER,)).fetchone()
    action = "ALTER" if exists else "CREATE"
    admin.execute(sql.SQL(action + " ROLE {} LOGIN PASSWORD {}").format(sql.Identifier(USER), sql.Literal(password)))
    if not admin.execute("SELECT 1 FROM pg_database WHERE datname = %s", (DATABASE,)).fetchone():
        admin.execute(sql.SQL("CREATE DATABASE {} OWNER {} ENCODING 'UTF8' TEMPLATE template0").format(
            sql.Identifier(DATABASE), sql.Identifier(USER)))


def save_address(address: str) -> None:
    text = ENV_FILE.read_text(encoding="utf-8-sig") if ENV_FILE.is_file() else ""
    line = f"DATABASE_URL={address}"
    if ADDRESS_LINE.search(text):
        text = ADDRESS_LINE.sub(lambda _: line, text)
    else:
        text = text + ("" if not text or text.endswith("\n") else "\n") + line + "\n"
    ENV_FILE.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=5432)
    port = parser.parse_args().port
    if works(current_address()):
        print("The app is already connected to PostgreSQL. Nothing to do.")
        return
    password = secrets.token_urlsafe(24)
    with connect_as_admin(port) as admin:
        create_database(admin, password)
    address = f"postgresql://{USER}:{password}@localhost:{port}/{DATABASE}"
    if not works(address):
        sys.exit("The new database user could not sign in. The app keeps using its current database.")
    tables = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT,
                            env={**os.environ, "DATABASE_URL": address}, check=False)
    if tables.returncode:
        sys.exit("The tables could not be created. The app keeps using its current database.")
    save_address(address)
    print("\nDone. The app now uses PostgreSQL. Close the app window if it is open and start the app again.\n"
          "Create your account again on the page, because the new database starts empty.")


if __name__ == "__main__":
    main()
