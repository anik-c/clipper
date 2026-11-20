"""Turn long videos into vertical short-form clips."""

import ssl as _ssl

__version__ = "0.1.0"

# Some Python builds (e.g. uv's standalone CPython with its bundled OpenSSL 3.0) fail with
# "SSLError: unknown error" when the first SSL context of the process is created on a
# background thread, which is where the web app downloads models and calls the AI model's API.
# Creating one on the importing (main) thread initializes OpenSSL properly.
try:
    _ssl.create_default_context()
except Exception:  # noqa: BLE001 - never block import; the real call will report the problem
    pass
