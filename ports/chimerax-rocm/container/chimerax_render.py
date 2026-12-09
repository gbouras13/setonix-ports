#!/usr/bin/env python
"""chimerax_render.py -- `chimerax-rocm render`: run a user's ChimeraX script with every image on the GPU, and exit non-zero on error.

    chimerax --offscreen --nogui --exit --script "chimerax_render.py FALLBACK SCRIPT"

ChimeraX itself runs this (`session` is ChimeraX's). It turns the ChimeraX-ROCm backend on (`rocm backend true fallback FALLBACK`),
opens SCRIPT (.cxc or .py) and waits for queued image writes (`rocm wait`). ChimeraX logs a failed command in a script and still exits
0 at `--exit`, so a refused image (`fallback false`: content the GPU path does not reproduce) would leave a batch job looking
successful with the image missing. Every error-level message logged while the script runs is collected here instead, and any one of
them ends the process with status 1 after the logs are flushed.
"""
import os
import sys

from chimerax.core.commands import quote_if_necessary, run
from chimerax.core.logger import PlainTextLog


class ErrorLog(PlainTextLog):
    """Collect error-level messages; pass everything on to the other logs."""
    excludes_other_logs = False

    def __init__(self):
        super().__init__()
        self.errors = []

    def log(self, level, msg):
        if level >= self.LEVEL_ERROR:
            self.errors.append(msg.strip())
        return False


fallback, script = sys.argv[1], sys.argv[2]
errors = ErrorLog()
session.logger.add_log(errors)                                          # noqa: F821  (ChimeraX's session)
try:
    run(session, "rocm backend true fallback %s" % fallback)            # noqa: F821
    run(session, "open %s" % quote_if_necessary(script))                # noqa: F821
    run(session, "rocm wait")                                           # noqa: F821
except Exception as e:                                                  # noqa: BLE001  (logged and counted below)
    session.logger.error("%s: %s" % (type(e).__name__, e))              # noqa: F821
finally:
    session.logger.remove_log(errors)                                   # noqa: F821
if errors.errors:
    print("[chimerax-rocm] render FAILED: %d error(s); the first: %s" % (len(errors.errors), errors.errors[0][:300]),
          file=sys.stderr, flush=True)
    sys.stdout.flush()
    os._exit(1)
