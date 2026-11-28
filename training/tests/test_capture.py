import numpy as np
import pytest
import torch

from xrender_train.capture import CaptureError, main, next_scene_dir, run_session, save_pair, slugify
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


class FakeGame:
    """Plays a script of hotkeys and answers grabs with the fake pair."""

    def __init__(self, keys, lr, hr, fail_on=()):
        self.keys, self.lr, self.hr = list(keys), lr, hr
        self.fail_on = set(fail_on)  # grab numbers (1-based) that raise CaptureError
        self.grabs, self.beeps, self.logs = 0, [], []

    def wait_key(self):
        return self.keys.pop(0) if self.keys else None

    def grab(self, want):
        self.grabs += 1
        if self.grabs in self.fail_on:
            raise CaptureError("the game window is minimized.")
        shot = self.lr if want == (self.lr.shape[1], self.lr.shape[0]) else self.hr
        assert (shot.shape[1], shot.shape[0]) == want
        return shot

    def run(self, root, scenes=None):
        return run_session(root, "gate", meta(), self.wait_key, self.grab, self.beeps.append,
                           log=self.logs.append, scenes=scenes)


def test_session_saves_scenes_until_keys_run_out(tmp_path):
    game = FakeGame(["shot", "shot", "shot", "shot"], *shots())
    assert game.run(tmp_path) == 2
    assert [d.name for d in sorted(tmp_path.iterdir())] == ["0001-gate", "0002-gate"]
    assert game.beeps == [True] * 4
    assert load_scene(tmp_path / "0002-gate").meta.captured  # stamped per scene


def test_session_stops_after_scenes(tmp_path):
    game = FakeGame(["shot"] * 6, *shots())
    assert game.run(tmp_path, scenes=1) == 1
    assert len(game.keys) == 4
    assert not any("Scene 2" in line for line in game.logs)


def test_session_failed_grab_keeps_the_step(tmp_path):
    # grab 2 (the first HR attempt) fails; pressing F9 again retries HR, not LR.
    game = FakeGame(["shot", "shot", "shot"], *shots(), fail_on={2})
    assert game.run(tmp_path) == 1
    assert game.beeps == [True, False, True]
    assert any("HR NOT TAKEN" in line and "minimized" in line for line in game.logs)


def test_session_reset_discards_lr(tmp_path):
    game = FakeGame(["shot", "reset", "shot", "shot"], *shots())
    assert game.run(tmp_path) == 1
    assert game.grabs == 3


def test_session_moved_camera_starts_over(tmp_path):
    lr, hr = shots()
    game = FakeGame(["shot", "shot"], lr, np.roll(hr, 4, axis=1))
    assert game.run(tmp_path) == 0
    assert game.beeps == [True, False]
    assert not any(tmp_path.iterdir())


def test_session_ctrl_c_returns_count(tmp_path):
    game = FakeGame(["shot", "shot"], *shots())
    keys = iter(["shot", "shot"])

    def wait_key():
        try:
            return next(keys)
        except StopIteration:
            raise KeyboardInterrupt from None

    assert run_session(tmp_path, "gate", meta(), wait_key, game.grab, game.beeps.append,
                       log=lambda *_: None) == 1


def test_main_refuses_off_windows(capsys):
    if __import__("sys").platform == "win32":
        pytest.skip("Windows runs the real capture")
    assert main(["--list"]) == 2
    assert "Windows only" in capsys.readouterr().err

