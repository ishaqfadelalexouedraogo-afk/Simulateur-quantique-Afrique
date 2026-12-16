"""Session HTTP commune avec reprises automatiques."""

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

AGENT = "simulateur-afrique/0.1 (recherche)"


def creer_session() -> requests.Session:
    session = requests.Session()
    reprises = Retry(
        total=4,
        connect=2,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    session.mount("https://", HTTPAdapter(max_retries=reprises))
    session.headers["User-Agent"] = AGENT
    return session
