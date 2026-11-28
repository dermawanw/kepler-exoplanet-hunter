import time
from pathlib import Path

import pytest

from kepler_exoplanet_hunter.data.fetch_lc import safe_item_path, target_timeout


def test_target_timeout_aborts_stalled_operation():
    with pytest.raises(TimeoutError, match="Timeout"), target_timeout(1):
        time.sleep(2)


def test_safe_item_path_rejects_traversal():
    with pytest.raises(ValueError, match="tidak valid"):
        safe_item_path(Path("items"), "../escape")