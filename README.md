# OPAL: Preference-Guided Crystal Generation

**Online Diffusion-DPO for efficient property-guided crystal generation with limited feedback.**

OPAL is a preference-based framework for aligning pretrained crystal diffusion models with target material properties. Using [MatterGen](https://github.com/microsoft/mattergen) as the pretrained generator, OPAL applies online Direct Preference Optimization (DPO) to guide crystal generation through pairwise comparisons rather than requiring continuous property rewards during generator fine-tuning.

> **Release status:** The repository is being prepared for public release. Source code, training configurations, and usage instructions will be added as the implementation is finalized.

## Overview

Property-guided crystal generation often relies on labeled structures or repeated property evaluations. For materials with computationally expensive functional properties, acquiring sufficient high-fidelity feedback can be challenging. OPAL addresses this problem by learning from relative preferences between candidate crystals.

The framework iteratively generates candidate structures, constructs preference pairs, and updates the diffusion model relative to a frozen pretrained reference. A learned preference model can provide efficient feedback for properties that are expensive to evaluate directly.

## Key Features

- **Online Diffusion-DPO:** Aligns a pretrained crystal diffusion model using preference pairs collected from newly generated structures.
- **Preference-based feedback:** Supports property-based comparisons and learned preference models without requiring calibrated continuous rewards for generator optimization.
- **Regularized optimization:** Incorporates reverse KL regularization and preference replay to constrain model updates and reuse previously collected feedback.
- **Efficient diffusion fine-tuning:** Subsamples diffusion timesteps when computing the preference loss while retaining the full diffusion sampling schedule for crystal generation.
- **Modular property evaluation:** Separates crystal generation, preference construction, and physical validation, enabling adaptation to different material properties.

## Framework

```mermaid
flowchart TD
    A[Pretrained MatterGen] --> B[Crystal generation]
    B --> C[Structure screening]
    C --> D[Property evaluator or preference model]
    D --> E[Preferred and less-preferred crystal pairs]
    E --> F[Preference replay]
    F --> G[Online Diffusion-DPO]
    A --> H[Frozen reference model]
    H --> G
    G --> I[Updated diffusion model]
    I --> B
    I --> J[Independent physical validation]
```

During each online loop, the current diffusion model generates candidate crystals. Screened structures are compared according to the target property, and the resulting preference pairs are used to fine-tune the generator. The frozen reference model provides a fixed reference for preference optimization. The updated model is then used for the next generation loop.

## Applications

### Formation Energy Benchmark

Formation energy is used as a benchmark to compare Online Diffusion-DPO with reward-based online reinforcement learning. Preference pairs are constructed according to the proximity of predicted formation energies to a target of −3.5 eV/atom.

| Method | Target achievement rate |
| --- | ---: |
| Reward-based online RL | 59.60% |
| Online Diffusion-DPO | 54.55% |

The target achievement rate is defined using a ±20% tolerance around the target formation energy. Online Diffusion-DPO achieves 91.5% of the success rate of reward-based online RL in this benchmark.

Subsampling 50 of the 1,000 diffusion timesteps for preference-loss computation reduces the measured training time by 56.8% compared with the full-timestep setting. This comparison concerns preference optimization, not acceleration of the crystal generation process.

### Ionic Conductivity Guided Crystal Generation

OPAL supports ionic conductivity guided generation of lithium-containing solid electrolytes using a learned preference model. Structural representations extracted from a pretrained MatterSim encoder are combined with LightGBM ranking to provide relative preference feedback during online fine-tuning.

The framework supports structure screening and independent molecular dynamics validation of selected candidates.

## Code and Data Availability

The following components are planned for release:

- Online Diffusion-DPO training and preference replay implementation
- Property evaluation and preference pair construction modules
- Ionic conductivity preference model
- Training configurations and crystal generation scripts
- Structure screening and evaluation utilities
- Environment setup and reproducibility instructions

The availability of model checkpoints and supporting datasets will be documented as release preparations are completed.

## Installation and Usage

See [docs/USAGE.md](docs/USAGE.md) for environment setup, dependency versions, required checkpoints and data, launch scripts, code layout and the hyper-parameter reference.

## Citation

Paper and citation information will be provided when available.

## License

Released under the MIT license — see [LICENSE](LICENSE). Third-party attribution (MatterGen, MatInvent and the runtime dependencies) is collected in [NOTICE](NOTICE).
