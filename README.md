# fheroes2 战斗 RL

本分支在 fheroes2 引擎上增加 PPO 战斗训练、模型评估和前瞻搜索。

- [RL 安装与使用](src/rl_env/README.md)
- [选定模型与历史 0.650 评估说明](src/rl_env/MODEL_CARD.md)
- [模型下载](https://github.com/ironfenx/fheroes2/releases/tag/rl-0650-v1)
- [后续开发分支](https://github.com/ironfenx/fheroes2/tree/codex/rl-development)

模型配合 Top-5 搜索的历史双侧平均胜率为 0.650，范围为指定英雄条件下的五组阵容。网络结构随源码发布，训练权重通过 Release 分发。

---

# fheroes2

**fheroes2** is a recreation of the Heroes of Might and Magic II game engine.

This open source multiplatform project, written from scratch, is designed to reproduce the original game with significant
improvements in gameplay, graphics and logic (including support for high-resolution graphics, improved AI, numerous fixes
and user interface improvements), breathing new life into one of the most addictive turn-based strategy games.

You can find a complete list of all of our changes and enhancements in [**this page**](docs/GAME_IMPROVEMENTS.md).

## Battle RL Research Extension

This repository also contains an optional reinforcement-learning (RL) environment for fheroes2 battles. The normal game remains usable on its own; start with the [installation guide](docs/INSTALL.md) if you only want to play the game.

The C++ battle engine remains responsible for game rules, native Rule AI, legal actions, and battle outcomes. A Python Gymnasium environment communicates with it over a local TCP connection, encodes each decision as a 9,768-value VT2 observation, and uses masked PPO to choose among the current state's legal action candidates. The 256 action slots are indices into that state's candidate list; they do not represent fixed commands across different states.

### Running the RL tools

Build the game using the [development guide](docs/DEVELOPMENT.md). Original game data is not included; see the [installation guide](docs/INSTALL.md) for requirements and legal sources. Set up the Python dependencies for your platform as described in [`src/rl_env/README.md`](src/rl_env/README.md). From `src/rl_env`, inspect the supported options with:

```shell
python train_large_policy.py --help
python evaluate_large_policy.py --help
```

### Repository layout

| Path | Purpose |
| --- | --- |
| `docs/` | Game installation, development, and project documentation |
| `src/fheroes2/` | C++ game engine, including the battle engine and RL bridge |
| `src/rl_env/` | Python battle environment, observation encoding, policies, training, and evaluation |

The RL guide describes the environment, training and evaluation entry points. The [model card](https://github.com/ironfenx/fheroes2/blob/codex/rl-stable/src/rl_env/MODEL_CARD.md) documents the checkpoint published in [GitHub Releases](https://github.com/ironfenx/fheroes2/releases). Model weights, training runs, TensorBoard logs, and original game data are kept out of the source repository.

The published `battle-ai-0650` result is a historical two-sided average win rate of 0.650 for the model combined with Top-5 search on five fixed army matchups with hero power 20 and extra spells. The model alone scored 0.510 in a separate evaluation. These results do not establish performance across every army, spell, map, or game mode; see the model card for the evaluation details and limits. The project's goal of reliably defeating native Rule AI across the full battle space remains in progress.

The repository's `codex/rl-stable` branch holds the published runtime, while `codex/rl-development` holds ongoing experiments that may not be release-ready.

<p align="center">
    <img src="docs/images/screenshots/screenshot_world_map.webp" width="820" alt="Screenshot of the world map">
</p>

<p align="center">
    <img src="docs/images/screenshots/screenshot_battle.webp" width="410" alt="Screenshot of the battle screen">
    <img src="docs/images/screenshots/screenshot_castle.webp" width="410" alt="Screenshot of the castle screen">
</p>

## Download and Install

Please follow the [**installation guide**](docs/INSTALL.md) to download and install fheroes2.

[![Github Downloads](https://img.shields.io/github/downloads/ihhub/fheroes2/total.svg)](https://github.com/ihhub/fheroes2/releases)

## Copyright

All rights for the original game and its resources belong to former The 3DO Company. These rights were transferred to Ubisoft.
We do not encourage and do not support any form of illegal usage of the original game. We strongly advise to purchase the original
game on [**GOG**](https://www.gog.com) or [**Ubisoft Store**](https://store.ubi.com) platforms. Alternatively, you can download a
free demo version of the game. Please refer to the [**installation guide**](docs/INSTALL.md) for more information.

## License

This project is licensed under the [**GNU General Public License v2.0**](https://github.com/ihhub/fheroes2/blob/master/LICENSE).

Initially, the project was developed on [**sourceforge**](https://sourceforge.net/projects/fheroes2/).

## Contribution and Development

This repository is a place for everyone. If you want to contribute, please read more to learn [**how you can contribute**](https://github.com/ihhub/fheroes2/wiki/F.A.Q.#q-how-can-i-contribute-to-the-project).

### Developing fheroes2 engine

To build the project from source, please follow [**this guide**](docs/DEVELOPMENT.md).

[![Build Status](https://github.com/ihhub/fheroes2/actions/workflows/push.yml/badge.svg)](https://github.com/ihhub/fheroes2/actions)
[![Bugs](https://sonarcloud.io/api/project_badges/measure?project=ihhub_fheroes2&metric=bugs)](https://sonarcloud.io/dashboard?id=ihhub_fheroes2)
[![Code Smells](https://sonarcloud.io/api/project_badges/measure?project=ihhub_fheroes2&metric=code_smells)](https://sonarcloud.io/dashboard?id=ihhub_fheroes2)
[![Duplicated Lines (%)](https://sonarcloud.io/api/project_badges/measure?project=ihhub_fheroes2&metric=duplicated_lines_density)](https://sonarcloud.io/dashboard?id=ihhub_fheroes2)

To assist with the graphical asset efforts of the project, please look at our [**graphical artist guide**](docs/GRAPHICAL_ASSETS.md).

If you would like to help translating the project, please read the [**translation guide**](docs/TRANSLATION.md).

### Developing fheroes2 documentation site

To build the [website](https://ihhub.github.io/fheroes2/) from source, please follow
[**this guide**](docs/WEBSITE_LOCAL_DEV.md).

## Donation

We accept donations via [**Patreon**](https://www.patreon.com/fheroes2), [**PayPal**](https://www.paypal.com/paypalme/fheroes2) or [**Boosty**](https://boosty.to/fheroes2).
All donations will be used only for the future project development as we do not consider this project as a source of income by any means.

[![Patreon Donate](https://img.shields.io/badge/Donate-Patreon-green.svg)](https://www.patreon.com/fheroes2)
[![Paypal Donate](https://img.shields.io/badge/Donate-PayPal-green.svg)](https://www.paypal.com/paypalme/fheroes2)
[![Boosty Donate](https://img.shields.io/badge/Donate-Boosty-green.svg)](https://boosty.to/fheroes2)

## Contacts

Follow us on social networks: [**Facebook**](https://www.facebook.com/groups/fheroes2) or [**VK**](https://vk.com/fheroes2).
We also have a [**Discord**](https://discord.gg/xF85vbZ) server to discuss the development of the project.

[![Facebook](https://img.shields.io/badge/Facebook-blue.svg)](https://www.facebook.com/groups/fheroes2)
[![VK](https://img.shields.io/badge/VK-blue.svg)](https://vk.com/fheroes2)
[![Discord](https://img.shields.io/discord/733093692860137523.svg?label=&logo=discord&logoColor=ffffff&color=7389D8&labelColor=6A7EC2)](https://discord.gg/xF85vbZ)

## Frequently Asked Questions (FAQ)

You can find answers to the most commonly asked questions on our [**F.A.Q. page**](https://github.com/ihhub/fheroes2/wiki/F.A.Q.).
