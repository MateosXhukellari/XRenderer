import numpy as np
import pytest
import torch

from xrender_train.capture import main, next_scene_dir, save_pair, slugify
from xrender_train.pairs import load_scene, write_scene

from test_pairs import fake_pair, meta


def shots(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(LR, HR) as (H, W, 3) uint8 numpy arrays, like dxcam returns."""
    lr, hr = fake_pair(seed)
    return lr.permute(1, 2, 0).numpy(), hr.permute(1, 2, 0).numpy()


def test_slugify():
    assert slugify("Ashina Castle — gate (dusk)") == "ashina-castle-gate-dusk"
    with pytest.raises(ValueError):
        slugify("!!!")


def test_next_scene_dir_numbers_after_existing(tmp_path):
    assert next_scene_dir(tmp_path, "a").name == "0001-a"
    lr, hr = fake_pair(0)
    write_scene(tmp_path / "0007-old", meta(), lr, hr)
    assert next_scene_dir(tmp_path, "New Bridge").name == "0008-new-bridge"


def test_save_pair_writes_a_loadable_scene(tmp_path):
    lr, hr = shots()
    folder = save_pair(tmp_path, "gate", meta(), lr, hr, log=lambda *_: None)
    s = load_scene(folder)
    assert s.name == "0001-gate"
    assert torch.equal(s.lr, torch.from_numpy(lr).permute(2, 0, 1))


def test_save_pair_refuses_moved_camera(tmp_path):
    lr, hr = shots()
    logs = []
    moved = np.roll(hr, 4, axis=1)
    assert save_pair(tmp_path, "gate", meta(), lr, moved, log=logs.append) is None
    assert "NOT SAVED" in logs[0]
    assert not any(tmp_path.iterdir())


def test_save_pair_rejects_wrong_resolution(tmp_path):
    lr, hr = shots()
    with pytest.raises(ValueError, match="Set the game's resolution to 96x64"):
        save_pair(tmp_path, "gate", meta(), lr, hr[:-2], log=lambda *_: None)
    with pytest.raises(ValueError, match="uint8"):
        save_pair(tmp_path, "gate", meta(), lr.astype(np.float32), hr, log=lambda *_: None)


def test_main_refuses_off_windows(capsys):
    if __import__("sys").platform == "win32":
        pytest.skip("Windows runs the real capture")
    assert main(["--list"]) == 2
    assert "Windows only" in capsys.readouterr().err

