"""Load the recorded experiment metrics if the table is empty."""

from api.db import SessionLocal
from api.service import seed_if_empty


def main() -> None:
    db = SessionLocal()
    try:
        added = seed_if_empty(db)
    finally:
        db.close()
    print(f"seeded {added}")


if __name__ == "__main__":
    main()
