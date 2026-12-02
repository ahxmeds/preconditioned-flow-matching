# Preconditioned Flow Matching

**Official implementation · NeurIPS 2026 · Sydney, Australia**

Shadab Ahamed, Eshed Gal, Md Shahriar Rahim Siddiqui, Simon Ghyselincks, Moshe Eliasof, and Eldad Haber

[Paper](https://arxiv.org/abs/2603.02337) · [Project page](https://ahxmeds.github.io/preconditioned-flow-matching/)

Preconditioned Flow Matching learns a transport in a more isotropic target space.
It first maps the target distribution through a reversible preconditioner, fits
a flow in the transformed space, and applies the inverse map to generated samples.
This code-only release contains training and inference for selected experiments.
Use the training commands below to generate model checkpoints.

<img src="project-page/assets/figures/fig1_concept.png" width="640" alt="Diagram of the probability paths before and after preconditioning">

## Installation

```bash
git clone https://github.com/ahxmeds/preconditioned-flow-matching.git
cd preconditioned-flow-matching
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Use Python 3.10–3.13. For MNIST, install with `python -m pip install -e '.[mnist]'`.
For LSUN Churches or Oxford Flowers-102, use `python -m pip install -e '.[images]'`.
The synthetic recipes run on CPU. For image training, install the matching
PyTorch and Torchvision builds for your CUDA environment before installing this
package. [PyTorch installation commands](https://pytorch.org/get-started/previous-versions/)

## Experiments

### Gaussian mixture quick start

```bash
recipe=configs/gaussian_mixture/three_mixed_anisotropy.yaml
run=outputs/gaussian_mixture/three_mixed_anisotropy

preconditioned-flow-matching prepare --config "$recipe" --plot
preconditioned-flow-matching train --config "$recipe"
preconditioned-flow-matching sample --config "$recipe" --checkpoint "$run/flow/last.pt" --plot
```

The target plot is written to `$run/target.png`. Generated points and their
comparison plot are written to `$run/samples/`. To train standard flow matching
on the same distribution, use `--set preconditioner.type=none` and a separate
`--output-dir`. Use the same override when sampling from that run. Select
`configs/gaussian/elongated.yaml` for the single Gaussian.

### MNIST

Choose `configs/mnist/no_preconditioner.yaml`, `configs/mnist/nf_preconditioner.yaml`
(Normalizing Flow), or `configs/mnist/fm_preconditioner.yaml` (Flow Matching).
The learned 64-dimensional VAE can be shared across all three recipes.

```bash
recipe=configs/mnist/no_preconditioner.yaml
shared=outputs/mnist/shared

preconditioned-flow-matching prepare --config "$recipe"
preconditioned-flow-matching train --config "$recipe" --stage vae --output-dir "$shared"
preconditioned-flow-matching train --config "$recipe" --vae-checkpoint "$shared/vae/best.pt"
preconditioned-flow-matching sample --config "$recipe" \
  --checkpoint outputs/mnist/no_preconditioner/flow/last.pt \
  --vae-checkpoint "$shared/vae/best.pt" --num-samples 100
```

Preparation downloads both MNIST splits. The VAE trains on the training split
using the Torchvision VGG16 `IMAGENET1K_V1` feature weights, downloaded on first use.
The latent flows use the combined splits. MNIST training also accepts
`torchrun --standalone --nproc-per-node=3 -m preconditioned_flow_matching train …`.
Batch sizes in the recipes are per process. The Flow Matching preconditioner
recipe retains the epoch 1620 snapshot from the two-stage training schedule.

### LSUN Churches and Oxford Flowers-102

Choose `configs/lsun_churches/flow_matching_preconditioner.yaml` or
`configs/oxford_flowers/flow_matching_preconditioner.yaml`. Each also has a
`no_preconditioner.yaml` recipe.

```bash
recipe=configs/lsun_churches/flow_matching_preconditioner.yaml
preconditioned-flow-matching prepare --config "$recipe"
preconditioned-flow-matching train --config "$recipe"
preconditioned-flow-matching sample --config "$recipe" \
  --checkpoint outputs/lsun_churches/flow_matching_preconditioner/flow/last.pt \
  --num-samples 64
```

Preparation caches the LSUN training split under the selected data directory
or downloads all three Flowers-102 splits using Torchvision. Images are resized
and center-cropped to 256×256, normalized to [−1, 1], and encoded into 4×32×32
latents. The frozen Stable Diffusion VAE is fetched on first use. The
preconditioned runs cache matched latent pairs locally. [LSUN dataset source](https://huggingface.co/datasets/tglcourse/lsun_church_train) · [Oxford Flowers-102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) · [VAE weights](https://huggingface.co/stabilityai/sd-vae-ft-mse)

The 256×256 recipes use the paper's model sizes and training budgets with
the archive's data preprocessing, latent pairing, and integration scheme.

## Training stages and sampling

`train` runs all required stages. Run a stage directly with `--stage vae`,
`--stage preconditioner`, or `--stage flow`. Use `--resume PATH` with that stage
to restore its training state. Each trained stage saves `config.yaml`, local
metrics, and a periodic `last.pt`. Sampling can resolve the VAE and
preconditioner from sibling stage directories or use paths passed with
`--vae-checkpoint` and `--preconditioner-checkpoint`. Image sampling writes
individual images and `grid.png`. Set `--steps` or `--nfe` for the main flow
and `--preconditioner-steps` for inverse flow integration. Use `--set` to
change recipe fields, for example `--set training.batch_size=16`.

## Citation

```bibtex
@misc{ahamed2026preconditionedflowmatching,
  title         = {Preconditioned Flow Matching},
  author        = {Ahamed, Shadab and Gal, Eshed and Siddiqui, Md Shahriar Rahim
                   and Ghyselincks, Simon and Eliasof, Moshe and Haber, Eldad},
  year          = {2026},
  eprint        = {2603.02337},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2603.02337}
}
```

## License

Code is licensed under [Apache 2.0](LICENSE). The image UNet is provided by
TorchCFM, which adapts OpenAI Guided Diffusion. External datasets and weights
retain their published terms. [TorchCFM](https://github.com/atong01/conditional-flow-matching) · [Guided Diffusion](https://github.com/openai/guided-diffusion)
