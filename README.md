# EuLLM Forge

Train, specialize, evaluate and export language models independently of [EuLLM Engine](https://github.com/eullm/eullm).

```bash
git clone --recursive https://github.com/eullm/forge.git
cd forge
python -m venv .venv
source .venv/bin/activate
python -m pip install -e './forge[dev]'
eullm-forge profiles
(cd forge && python -m pytest -q)
```

[Pipeline and Docker](docs/forge.md) · [Training](forge/training/README.md) · [Legal-IT experiments](docs/legal-it-experiments.md) · [Research](docs/research/) · [Contributing](CONTRIBUTING.md)

## Project origins

I3K Technologies Srl and community contributors first developed Forge in the [EuLLM repository](https://github.com/eullm/eullm). As the project grew to cover distributed training, continued pretraining, fine-tuning and knowledge distillation, Forge moved to its own repository with an independent roadmap and release cycle. The migration preserves the Forge contribution history and the AGPL-3.0-or-later license.

| Project | Purpose |
| --- | --- |
| [EuLLM Engine](https://github.com/eullm/eullm) | Run and deploy AI models on your own infrastructure. |
| [EuLLM Forge](https://github.com/eullm/forge) | Train, fine-tune and specialize AI models. |

## Contributors

Special thanks to [Gabriele Pau](https://github.com/Gabriele06-local) for his work on Forge, including [improvements to evaluation data filtering](https://github.com/eullm/eullm/pull/1697). We also thank everyone who contributed to Forge in its original home.

## Migration and clusters

The original [source snapshot](https://github.com/eullm/eullm/tree/91557a6465760140822c0a3fa37c9b6541b33569) maps to dfafb3699a30d267ce5412505f32651ecfd41d08. The [commit map](docs/migration/commit-map.txt) records retained history from main. The forge/ directory stays in place for scripts and job plans. The optional llama.cpp submodule is pinned to the original revision for Docker and JUPITER.

Historical records refer to the old checkout. Stage a separate clone before switching jobs. Some legacy plans explicitly use $WORK/eullm. Never replace an active job's checkout. Set EULLM_REPO to the Forge root for scripts supporting it. For optional Leonardo Engine comparisons set ENGINE_REPO to a separate recursive Engine clone (default $WORK/eullm-engine-src). Keep data, credentials, private recipes and checkpoints outside Git.

## License

[AGPL-3.0-or-later](LICENSE). Existing contributor rights and notices remain in effect. See [CLA](CLA.md) for the I3K Technologies Srl licensing terms.
