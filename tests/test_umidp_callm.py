"""UmiDp's CALL-M additions: the whole-body mode in the action and its fixed normalizer
range.

Run from the repository root with the UMI submodule checked out: ``python -m pytest tests``.
UmiDp imports UMI's code, which needs UMI's own dependencies (``pip install -e .[umi-dp]``);
without them this module is skipped.
"""

import types

import numpy as np
import pytest
import torch

pytest.importorskip("zarr", reason="UMI's dependencies: pip install -e .[umi-dp]")

from robo_manip_baselines.common import DataKey  # noqa: E402
from robo_manip_baselines.policy.umi_dp.TrainUmiDp import TrainUmiDp  # noqa: E402
from robo_manip_baselines.policy.umi_dp.UmiDpDataset import (  # noqa: E402
    EEF_POS_KEY,
    EEF_ROT_KEY,
    GRIPPER_KEY,
    LOW_DIM_KEYS,
    WBC_MODE_RANGE,
    get_action_dim,
    get_extra_action_keys,
)

UMI_ACTION_KEYS = [DataKey.COMMAND_EEF_POSE, DataKey.COMMAND_GRIPPER_JOINT_POS]
MODE_ACTION_KEYS = [*UMI_ACTION_KEYS, DataKey.COMMAND_WBC_MODE]
LOW_DIM_SIZES = {EEF_POS_KEY: 3, EEF_ROT_KEY: 6, GRIPPER_KEY: 1}


def test_the_mode_adds_a_four_way_one_hot_after_umis_ten_action_dims():
    assert get_action_dim(UMI_ACTION_KEYS) == 10
    assert get_extra_action_keys(UMI_ACTION_KEYS) == []
    assert get_action_dim(MODE_ACTION_KEYS) == 14
    assert get_extra_action_keys(MODE_ACTION_KEYS) == [DataKey.COMMAND_WBC_MODE]


class OneModeDataset(torch.utils.data.Dataset):
    """Samples shaped like UmiDpDataset's, from demos that only ever used the arm mode."""

    def __init__(self, n=40, obs_horizon=2, action_horizon=16):
        rng = np.random.default_rng(0)
        self.load_images = True
        self.items = []
        for _ in range(n):
            action = np.zeros((action_horizon, 14), dtype=np.float32)
            action[:, :3] = rng.uniform(-0.5, 0.5, (action_horizon, 3))
            action[:, 3:9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]  # identity rotation, 6D
            action[:, 9] = rng.uniform(0.0, 255.0, action_horizon)
            action[:, 11] = 1.0  # the second mode, arm, and no other
            obs = {
                key: rng.uniform(-1.0, 1.0, (obs_horizon, size)).astype(np.float32)
                for key, size in LOW_DIM_SIZES.items()
            }
            self.items.append({"obs": obs, "action": action})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def test_fit_normalizer_fixes_the_mode_range_so_an_unused_mode_still_normalizes():
    """Demos that only ever used one mode still give every mode column the range [0, 1]."""
    assert set(LOW_DIM_KEYS) == set(LOW_DIM_SIZES)
    assert WBC_MODE_RANGE == (0.0, 1.0)
    dataset = OneModeDataset()
    trainer = types.SimpleNamespace(
        args=types.SimpleNamespace(
            num_workers=0, action_keys=MODE_ACTION_KEYS, camera_names=["hand", "base"]
        )
    )

    normalizer = TrainUmiDp.fit_normalizer(trainer, dataset)

    assert dataset.load_images  # restored after the low-dim pass
    one_hots = torch.zeros((4, 14), dtype=torch.float32)
    one_hots[:, 10:] = torch.eye(4)
    actions = torch.tensor(np.concatenate([item["action"] for item in dataset.items]))
    with torch.no_grad():  # the normalizer's parameters require grad
        normalized_one_hots = normalizer["action"].normalize(one_hots).numpy()
        out = normalizer["action"].normalize(actions).numpy()
    np.testing.assert_allclose(normalized_one_hots[:, 10:], 2 * np.eye(4) - 1, atol=1e-6)
    # The rest of the action as UMI has it: position and gripper fitted, rotation as is.
    np.testing.assert_allclose(out[:, :3].min(axis=0), -1.0, atol=1e-5)
    np.testing.assert_allclose(out[:, :3].max(axis=0), 1.0, atol=1e-5)
    np.testing.assert_allclose(out[:, 3:9], actions.numpy()[:, 3:9], atol=1e-6)
    assert out[:, 9].min() == pytest.approx(-1.0, abs=1e-5)
    assert out[:, 9].max() == pytest.approx(1.0, abs=1e-5)

