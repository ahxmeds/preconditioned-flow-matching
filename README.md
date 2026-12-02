# Preconditioned Flow Matching

> **Preconditioned Flow Matching** · NeurIPS 2026 (Main Track) · Shadab Ahamed, Eshed Gal, Md Shahriar Rahim Siddiqui, Simon Ghyselincks, Moshe Eliasof, and Eldad Haber

[NeurIPS paper](https://neurips.cc/virtual/2026/loc/sydney/poster/153969) · [Project page](https://ahxmeds.github.io/preconditioned-flow-matching/)

Preconditioned Flow Matching learns a transport in a more isotropic target space.
It first maps the target distribution through a reversible preconditioner, fits
a flow in the transformed space, and applies the inverse map to generated samples.
This code-only release contains training and inference for selected experiments.
Use the training commands below to generate model checkpoints.

<p align="center">
  <img src="project-page/assets/figures/fig1_concept.png" width="420" alt="Diagram of the probability paths before and after preconditioning">
</p>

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

### Image datasets

- **MNIST.** Choose `configs/mnist/no_preconditioner.yaml`,
  `configs/mnist/nf_preconditioner.yaml` (Normalizing Flow), or
  `configs/mnist/fm_preconditioner.yaml` (Flow Matching). Train the
  64-dimensional VAE once and share it across all three recipes.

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

  Preparation downloads both MNIST splits. The VAE uses the training split
  and Torchvision VGG16 `IMAGENET1K_V1` feature weights, downloaded on first use.
  The latent flows use the combined splits. MNIST training also accepts
  `torchrun --standalone --nproc-per-node=3 -m preconditioned_flow_matching train …`.
  Batch sizes are per process. The Flow Matching preconditioner recipe saves
  the epoch 1620 snapshot.
- **LSUN Churches.** Recipes are in `configs/lsun_churches/`. Preparation caches
  the training split under the selected data directory. [LSUN dataset source](https://huggingface.co/datasets/tglcourse/lsun_church_train)
- **Oxford Flowers-102.** Recipes are in `configs/oxford_flowers/`. Preparation
  downloads all three splits using Torchvision. [Oxford Flowers-102 dataset](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)

For LSUN Churches or Oxford Flowers-102, set `dataset` to `lsun_churches` or
`oxford_flowers`. Choose `flow_matching_preconditioner` or `no_preconditioner`
for `variant`.

```bash
dataset=lsun_churches
variant=flow_matching_preconditioner
recipe="configs/$dataset/$variant.yaml"
run="outputs/$dataset/$variant"

preconditioned-flow-matching prepare --config "$recipe"
preconditioned-flow-matching train --config "$recipe"
preconditioned-flow-matching sample --config "$recipe" \
  --checkpoint "$run/flow/last.pt" --num-samples 64
```

Both datasets use images resized and center-cropped to 256×256, normalized
to [−1, 1], and encoded into 4×32×32 latents. The frozen Stable Diffusion VAE
is fetched on first use. The preconditioned runs cache matched latent pairs
locally. [VAE weights](https://huggingface.co/stabilityai/sd-vae-ft-mse)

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
@inproceedings{ahamed2026preconditionedflowmatching,
  title     = {Preconditioned Flow Matching},
  author    = {Ahamed, Shadab and Gal, Eshed and Siddiqui, Md Shahriar Rahim
               and Ghyselincks, Simon and Eliasof, Moshe and Haber, Eldad},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems},
  year      = {2026},
  url       = {https://neurips.cc/virtual/2026/loc/sydney/poster/153969}
}
```

## License

Code is licensed under [Apache 2.0](LICENSE). The image UNet is provided by
TorchCFM, which adapts OpenAI Guided Diffusion. External datasets and weights
retain their published terms. [TorchCFM](https://github.com/atong01/conditional-flow-matching) · [Guided Diffusion](https://github.com/openai/guided-diffusion)
