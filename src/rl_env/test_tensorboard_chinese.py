"""Verify that both project and SB3 TensorBoard tags are written in Chinese."""

import glob
import os
import re
import tempfile

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from train_ppo import TENSORBOARD_TAGS_ZH, configure_chinese_tensorboard


def main():
    assert all(re.search(r"[A-Za-z]", tag) is None for tag in TENSORBOARD_TAGS_ZH.values())
    with tempfile.TemporaryDirectory() as directory:
        logger = configure_chinese_tensorboard(directory, "test")
        logger.record("episode/reward", 1.0)
        logger.record("train/policy_gradient_loss", 2.0)
        logger.record("time/fps", 3.0)
        logger.dump(1)
        logger.close()

        event_file = glob.glob(os.path.join(directory, "**", "events.out.tfevents.*"), recursive=True)[0]
        tags = set(EventAccumulator(event_file).Reload().Tags()["scalars"])
        assert tags == {"局统计/总奖励", "训练指标/策略梯度损失", "训练性能/每秒步数"}, tags
        print("PASS: TensorBoard tags are localized to Chinese")


if __name__ == "__main__":
    main()
