from database.repository import Repository
from database.session import SessionLocal

_repo: Repository | None = None


def get_repo() -> Repository:
    global _repo
    if _repo is None:
        _repo = Repository(SessionLocal)
    return _repo
