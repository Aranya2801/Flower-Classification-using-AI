# Flower classification on Oxford Flowers-102

If you want to recognise flower species from a handful of photos, which helps
more: a better architecture, a model with higher ImageNet accuracy, or a model
pretrained on more data?

This repo is a small study on the standard [Oxford 102 Flowers](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)
benchmark (Nilsback & Zisserman, 2008). I took ten ImageNet-pretrained backbones,
froze them, and trained only a linear classifier on the official 20 images per
class. Then I looked at few-shot behaviour, calibration, full fine-tuning, label
overlap with ImageNet-22k, and the mistakes the models make.

Everything ran on a 2-core CPU with no GPU, so the models are small to mid-sized
and the whole pipeline is cheap to reproduce.

![frozen backbones](figures/backbones.png)

## Main findings

1. Pretraining data has a much bigger effect than architecture. The same Swin-T
   goes from 91.4% (ImageNet-1k) to 99.3% (ImageNet-22k) top-1 with a linear
   probe, and the same MobileNetV3-Large from 93.1% to 98.2%. With 22k features,
   a nearest-class-mean classifier with no trained weights reaches 99.2%, and
   one photo per class is enough for 93-95%.
2. ImageNet accuracy does not predict flower accuracy among the 1k-only models.
   MobileNetV3, the weakest of them on ImageNet (75.8%), gives the best flower
   features (93.1%). ConvNeXt-nano (80.8% on ImageNet) gives the worst (87.0%).
   ResNet-50 trained with the heavy "A1" recipe is 2.8 points better on ImageNet
   than the old gluon ResNet-50 and no better on flowers.
3. For MobileNetV3, the extra ImageNet-1k fine-tuning stage after 21k
   pretraining costs 3.6 points (98.2% -> 94.6%). ViT-B/16 went through the same
   two stages and still gets 99.3%, so this does not hold for every model.
4. Label overlap doesn't explain the 22k gain. 53 of the 102 flower names are
   exact ImageNet-22k categories (only one, artichoke, is in ImageNet-1k), yet
   Swin-T 22k improves about as much on the other 49 classes.
5. The way the probe is tuned decides how well calibrated it is. Picking the L2
   strength by validation accuracy gave probes with up to 13.5% expected
   calibration error, and every one of the ten was under-confident (fitted
   temperature below 1). Picking it by validation NLL
   cost at most 0.4 points of accuracy and kept ECE at or under 5.3%, with no
   temperature scaling.
6. Full fine-tuning was not worth it here. With a fixed recipe and 20 images
   per class, fine-tuning helped the 1k MobileNetV3 (93.1% -> 94.5%) and hurt the
   21k one (98.2% -> 95.8%), and both fine-tuned models ended up badly
   under-confident (ECE above 20%).

## Setup

### Data

Official split: train + val (10 + 10 images per class, 2040 total) for
training, the official 6149-image test set for every number reported below. No
hyperparameter was chosen on the test set. For choosing hyperparameters I hold
out 4 images per class from train+val (seeded, `flowerclf/data.py:dev_split`),
fit on the remaining 16, then refit on all 20 with the chosen setting.

### Backbones

All from [timm](https://github.com/huggingface/pytorch-image-models).
Every image is resized to 256 (bicubic) and centre-cropped to 224, the same for
every model, with each model's own normalisation. Features are the pooled
pre-classifier activations. The training set gets both the image and its mirror
image; at test time the two feature vectors are averaged.

| short name | timm checkpoint | pretraining |
|---|---|---|
| resnet50_gluon | `resnet50.gluon_in1k` | ImageNet-1k |
| resnet50_a1 | `resnet50.a1_in1k` | ImageNet-1k ("ResNet strikes back" A1) |
| effnet_b0 | `efficientnet_b0.ra_in1k` | ImageNet-1k |
| convnext_nano | `convnext_nano.d1h_in1k` | ImageNet-1k |
| swin_t_in1k | `swin_tiny_patch4_window7_224.ms_in1k` | ImageNet-1k |
| swin_t_in22k | `swin_tiny_patch4_window7_224.ms_in22k` | ImageNet-22k |
| mnv3_in1k | `mobilenetv3_large_100.ra_in1k` | ImageNet-1k |
| mnv3_in21k | `mobilenetv3_large_100.miil_in21k` | ImageNet-21k (MIIL) |
| mnv3_in21k_ft1k | `mobilenetv3_large_100.miil_in21k_ft_in1k` | 21k, then fine-tuned on 1k |
| vit_b16_in21k | `vit_base_patch16_224.orig_in21k_ft_in1k` | 21k, then fine-tuned on 1k |

### Classifiers on frozen features

- logistic regression (L-BFGS, standardised features, C from a grid of 10 values)
- nearest class mean with cosine similarity (features centred first)
- 10-nearest-neighbour vote

### Fine-tuning

One fixed recipe, decided before looking at any test number:
AdamW, lr 1e-3 for the new head and 1e-4 for the backbone, 5 warmup epochs then
cosine, weight decay 0.05, label smoothing 0.1, random resized crop + flip +
mild colour jitter (no hue jitter, since colour is a real cue for flowers),
30 epochs, batch 32.

## Results

### Linear probe, 20 images per class

| backbone | pretrain | dim | C | top-1 | top-5 | mean/class | 10-NN | NCM | ECE | ECE after T | T | extract (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ViT-B/16 (21k->1k) | 21k -> 1k | 768 | 0.1 | 99.33 | 99.95 | 99.37 | 98.78 | 98.93 | 2.2 | 0.2 | 0.55 | 40.8 |
| Swin-T (22k) | 22k | 768 | 1.0 | 99.32 | 99.95 | 99.39 | 99.01 | 99.19 | 0.3 | 0.3 | 0.93 | 20.7 |
| MobileNetV3-L (21k) | 21k | 1280 | 30.0 | 98.16 | 99.79 | 98.37 | 96.80 | 95.61 | 0.7 | 0.5 | 0.80 | 2.6 |
| MobileNetV3-L (21k->1k) | 21k -> 1k | 1280 | 0.1 | 94.57 | 98.91 | 95.34 | 88.52 | 88.49 | 8.3 | 0.7 | 0.55 | 3.5 |
| MobileNetV3-L (1k) | 1k | 1280 | 0.03 | 93.10 | 98.81 | 94.15 | 86.71 | 86.21 | 13.5 | 0.7 | 0.51 | 2.3 |
| Swin-T (1k) | 1k | 768 | 0.3 | 91.40 | 98.26 | 93.11 | 81.23 | 80.31 | 4.7 | 0.9 | 0.76 | 20.4 |
| EfficientNet-B0 (1k) | 1k | 1280 | 1.0 | 90.32 | 97.69 | 91.22 | 84.13 | 82.53 | 1.1 | 3.1 | 0.74 | 4.6 |
| ResNet-50 (gluon, 1k) | 1k | 2048 | 1.0 | 87.97 | 97.01 | 89.42 | 78.39 | 76.86 | 1.6 | 2.4 | 0.93 | 11.0 |
| ResNet-50 (RSB A1, 1k) | 1k | 2048 | 0.1 | 87.82 | 97.09 | 89.13 | 76.91 | 75.13 | 11.9 | 1.7 | 0.58 | 13.0 |
| ConvNeXt-nano (1k) | 1k | 640 | 0.1 | 86.99 | 96.96 | 88.42 | 72.09 | 71.56 | 9.7 | 0.9 | 0.71 | 7.9 |

`C` is the inverse L2 strength picked on the dev split. ECE is 15-bin expected
calibration error. T is fitted on the dev split using the probe trained on the
other 16 images per class, then applied to the final probe trained on all 20.

### Pretraining data vs. architecture

Same architecture, different pretraining data (linear probe top-1 / 1-shot NCM):

| architecture | ImageNet-1k | ImageNet-21k/22k | 21k then 1k |
|---|---|---|---|
| Swin-T | 91.40 / 46.1 | 99.32 / 93.6 | - |
| MobileNetV3-L | 93.10 / 54.8 | 98.16 / 79.4 | 94.57 / 57.4 |
| ResNet-50, two recipes | gluon 87.97 / 45.2, A1 87.82 / 41.1 | - | - |

The 1k-only models don't follow ImageNet accuracy at all: Spearman rho between
ImageNet top-1 and flower top-1 is -0.37 over those 6 models (small n, so read
it as "no relationship", not as a real negative trend). MobileNetV3 was a
surprise to me. It is the weakest of them on ImageNet and the best on flowers,
and also the cheapest to run (2.3 min to embed the whole dataset on CPU vs 13
for ResNet-50).

The MobileNetV3 21k checkpoint loses 3.6 points when it is further fine-tuned on
ImageNet-1k. ViT-B/16 went through the same 21k -> 1k route and still gets 99.33,
so this is not a general rule. I don't have the 21k-only ViT weights to compare
against directly.

![imagenet vs flowers](figures/imagenet_vs_flowers.png)

### Few-shot

k images per class sampled from train+val, 5 random draws per k, tested on all
6149 test images. There is no validation data at k = 1, so the logistic
regression reuses the C picked for the full-data probe. That gives it a small
unfair edge, which makes the nearest-class-mean results at 1-2 shots more
impressive.

![few shot](figures/few_shot.png)

Logistic regression (mean +- std over 5 draws):

| backbone | k=1 | k=2 | k=4 | k=8 | k=16 |
|---|---|---|---|---|---|
| ViT-B/16 (21k->1k) | 94.7 +- 0.6 | 97.4 +- 0.4 | 98.4 +- 0.3 | 99.1 +- 0.1 | 99.3 +- 0.0 |
| Swin-T (22k) | 93.3 +- 0.8 | 97.2 +- 0.3 | 98.7 +- 0.3 | 99.1 +- 0.1 | 99.3 +- 0.0 |
| MobileNetV3-L (21k) | 77.7 +- 0.7 | 88.7 +- 0.7 | 93.4 +- 0.6 | 95.9 +- 0.5 | 97.8 +- 0.2 |
| MobileNetV3-L (21k->1k) | 54.0 +- 2.0 | 71.6 +- 1.5 | 83.0 +- 0.9 | 89.4 +- 0.5 | 93.7 +- 0.5 |
| MobileNetV3-L (1k) | 50.5 +- 1.8 | 68.0 +- 1.3 | 80.6 +- 0.8 | 87.1 +- 0.7 | 91.9 +- 0.3 |
| Swin-T (1k) | 45.6 +- 1.6 | 62.4 +- 1.6 | 76.6 +- 0.5 | 84.6 +- 0.4 | 90.1 +- 0.2 |
| EfficientNet-B0 (1k) | 44.8 +- 1.2 | 61.2 +- 1.0 | 75.9 +- 0.7 | 84.3 +- 0.6 | 89.3 +- 0.9 |
| ResNet-50 (gluon, 1k) | 42.5 +- 1.3 | 58.0 +- 0.8 | 71.6 +- 0.9 | 81.0 +- 0.4 | 87.0 +- 0.5 |
| ResNet-50 (RSB A1, 1k) | 34.8 +- 1.1 | 51.1 +- 1.5 | 68.2 +- 0.6 | 78.3 +- 0.7 | 86.1 +- 0.2 |
| ConvNeXt-nano (1k) | 36.9 +- 1.2 | 53.0 +- 1.2 | 67.9 +- 0.9 | 78.3 +- 0.8 | 85.4 +- 0.5 |

Nearest class mean:

| backbone | k=1 | k=2 | k=4 | k=8 | k=16 |
|---|---|---|---|---|---|
| ViT-B/16 (21k->1k) | 94.7 +- 0.6 | 97.0 +- 0.4 | 98.0 +- 0.3 | 98.5 +- 0.1 | 98.8 +- 0.1 |
| Swin-T (22k) | 93.6 +- 0.6 | 96.8 +- 0.4 | 98.1 +- 0.3 | 98.8 +- 0.1 | 99.1 +- 0.0 |
| MobileNetV3-L (21k) | 79.4 +- 0.9 | 88.6 +- 0.6 | 92.2 +- 0.7 | 94.0 +- 0.6 | 95.4 +- 0.2 |
| MobileNetV3-L (21k->1k) | 57.4 +- 1.3 | 71.8 +- 0.7 | 80.4 +- 0.7 | 85.0 +- 0.3 | 88.0 +- 0.3 |
| MobileNetV3-L (1k) | 54.8 +- 0.9 | 68.1 +- 0.5 | 77.4 +- 1.0 | 82.4 +- 0.5 | 85.6 +- 0.2 |
| Swin-T (1k) | 46.1 +- 1.6 | 58.9 +- 1.2 | 70.1 +- 0.4 | 75.9 +- 0.3 | 79.8 +- 0.2 |
| EfficientNet-B0 (1k) | 49.1 +- 1.2 | 62.2 +- 0.9 | 73.0 +- 0.6 | 78.6 +- 0.3 | 81.9 +- 0.4 |
| ResNet-50 (gluon, 1k) | 45.2 +- 1.3 | 57.0 +- 0.3 | 66.5 +- 1.0 | 72.2 +- 0.5 | 76.1 +- 0.2 |
| ResNet-50 (RSB A1, 1k) | 41.1 +- 1.3 | 53.9 +- 1.2 | 64.7 +- 0.6 | 70.2 +- 0.3 | 74.5 +- 0.5 |
| ConvNeXt-nano (1k) | 35.6 +- 1.4 | 47.3 +- 0.8 | 58.1 +- 0.8 | 65.8 +- 0.5 | 70.6 +- 0.2 |

With 22k/21k features, one photo per class is enough for 93-95%. The 1k-only
models need 16 per class to get to the same range as MobileNetV3-21k at 2 per
class. At one shot the nearest-class-mean classifier matches or beats logistic
regression for 9 of the 10 models, at two shots they are about even, and from
four shots on the trained probe is ahead for every model, by up to 15 points
for the 1k models at 16 shots.

### Fine-tuning vs. frozen features

Both MobileNetV3-L checkpoints, same recipe, same seed, 30 epochs on the 2040
train+val images, about an hour each on the CPU:

| MobileNetV3-L | linear probe top-1 | fine-tuned top-1 | fine-tuned ECE |
|---|---|---|---|
| ImageNet-1k | 93.10 | 94.47 | 24.4 |
| ImageNet-21k | 98.16 | 95.79 | 21.8 |

![fine-tuning curves](figures/finetune_curve.png)

Both models reach close to 100% training accuracy by epoch 8, so most of the
run is spent memorising 2040 images. For the 1k model that still beats its
frozen features, which aren't very good for flowers to begin with. For the 21k
model it wipes out more than it adds: the fine-tuned model gets 259 test images
wrong versus 113 for the probe, and only 54 of the probe's mistakes get fixed.
Fine-tuning closes the 1k-vs-21k gap from 5.1 points to 1.3, mostly by making
the better model worse.

The very high ECE comes from label smoothing (it caps the confidence the model
learns to give) combined with near-perfect accuracy on training data. I didn't
re-tune the recipe after seeing these numbers, since that would mean tuning on
the test set. Linear-probe-then-fine-tune (initialise the head from the probe,
then use a lower backbone learning rate) is the obvious thing to try next.

### Calibration

![reliability](figures/reliability.png)

The plot shows the worst case, MobileNetV3 (1k) with C picked by dev
accuracy. It is under-confident in every bin: predictions made with about 50%
confidence are right about 80% of the time, and ECE is 13.5%. The numbers at
the bottom of the bars are how many test images fall in each bin. A single
temperature (T = 0.51, fitted on the 408 dev images) brings it to 0.7%.

Across the ten backbones:

- picked by dev accuracy, ECE ranged from 0.3% to 13.5%; four probes were above 8%
- after temperature scaling every probe was at or below 3.1%, but on the
  three that were already well calibrated (EfficientNet-B0, gluon ResNet-50,
  Swin-T 22k) it made things the same or slightly worse, for example
  EfficientNet-B0 went 1.1% -> 3.1%. A temperature fitted on 408 images
  is noisy.
- picking C by dev NLL instead gave ECE between 0.3% and 5.3% with no
  temperature at all, and cost at most 0.38 points of top-1 (for gluon
  ResNet-50 it was actually 1.3 points better)

Strong L2 regularisation shrinks the logits. That is why the accuracy-picked
probes err on the under-confident side, the opposite of what deep nets usually do.

### Does ImageNet-22k already know these flowers?

`scripts/label_overlap.py` matches each of the 102 class names against the
synset names of ImageNet-1k and ImageNet-22k (timm ships them, so it runs offline).

| | exact name match | partial match | no match |
|---|---|---|---|
| ImageNet-1k | 1 (artichoke) | 1 (rose) | 100 |
| ImageNet-22k | 53 | 7 | 42 |

Per-class test accuracy of the Swin-T linear probes, split by whether the class
name is an exact ImageNet-22k category:

| classes | n | Swin-T 1k | Swin-T 22k | gain |
|---|---|---|---|---|
| exact match in 22k | 53 | 92.7 | 99.4 | +6.7 |
| not an exact match | 49 | 93.6 | 99.4 | +5.9 |

If the 22k advantage came mostly from having trained on these exact labels,
the first row should gain much more than the second. It gains a bit more, but
the 22k model is just as good on the classes it has (as far as names go) never
been trained to recognise.

Two caveats. Name matching misses classes that ImageNet lists under a Latin
or different common name, so "not an exact match" does not mean "not in 22k".
And this only checks labels: I can't rule out that some Oxford test photos
are also in ImageNet-22k.

### Error analysis

Comparing the two Swin-T probes on the 6149 test images:

| | Swin-T 22k right | Swin-T 22k wrong |
|---|---|---|
| Swin-T 1k right | 5601 | 19 |
| Swin-T 1k wrong | 506 | 23 |

So the 22k features fix 506 of the 1k model's 529 mistakes. The 1k model's
errors pile up on petunia: it is the worst class (63.9% correct), and four of
the six most common confusions are petunia predicted as hibiscus, morning
glory, azalea or pink primrose. These are all broad, open, trumpet- or
saucer-shaped flowers that come in the same pinks, purples and whites.

The 22k model has 42 errors left. The largest group is camellia <-> mallow
(13 of the 42), then sword lily (gladiolus, 84.5% correct, confused with five
different classes). Sword lily comes in almost every colour, so colour is no
help there.

Swin-T 22k and ViT-B/16 have nearly the same accuracy but share only 15 of
their errors. Averaging their predicted probabilities gives 99.59% top-1
(25 errors).

![confused pairs](figures/confused_pairs.png)

Grad-CAM on the fine-tuned MobileNetV3 (21k), four correct and four wrong test
images picked at random (seed 0). The top row is the input, the bottom row
the heat map for the predicted class:

![grad-cam](figures/gradcam.png)

For the correct ones the model looks at the parts a field guide would point
to: the spots inside the foxglove, the corona filaments of the passion flower,
the dark lines at the centre of the pansy. Among the errors, the globe flower
predicted as yellow iris has most of the heat on a fly sitting on the petal.

## Running it

```bash
pip install -r requirements.txt

# 1. images + labels (about 330 MB), and a check of data/splits against setid.mat
python scripts/prepare_data.py

# 2. frozen features for every backbone (CPU: 2 min for MobileNet, ~40 min for ViT-B)
python scripts/extract_features.py
python scripts/extract_features.py --backbones mnv3_in21k swin_t_in22k   # or just some

# 3. probes, few-shot curves, label overlap
python scripts/linear_probe.py
python scripts/few_shot.py
python scripts/label_overlap.py

# 4. fine-tuning (about an hour per MobileNet on 2 CPU cores)
python scripts/finetune.py --backbone mnv3_in21k
python scripts/finetune.py --backbone mnv3_in1k

# 5. errors, figures, tables
python scripts/error_analysis.py --logits features/swin_t_in1k_test_logits.npy features/swin_t_in22k_test_logits.npy --tag swin_t_in1k
python scripts/error_analysis.py --logits features/swin_t_in22k_test_logits.npy features/vit_b16_in21k_test_logits.npy --tag swin_t_in22k
python scripts/error_analysis.py --logits features/mnv3_in21k_finetuned_test_logits.npy features/mnv3_in21k_test_logits.npy --tag mnv3_in21k_finetuned --gradcam mnv3_in21k
python scripts/make_figures.py

# classify your own photos (frozen Swin-T 22k + the saved probe, 99.3% on the test set)
python scripts/predict.py my_flower.jpg
python scripts/predict.py my_flower.jpg --backbone mnv3_in21k   # much faster on CPU, 98.2%
```

On Windows, use `set FLOWERS_JPG=C:\path\to\jpg` (or `$env:FLOWERS_JPG=...` in
PowerShell) if the images are not in `data/jpg`.

`python -m pytest tests` checks the split sizes, the metrics and the
temperature fit.

All numbers in this README come from `results/` (`results/tables.md` is
generated by `make_figures.py`), so they can be checked against the json files.

## Layout

```
flowerclf/        data loading, backbones, metrics, probes
scripts/          one script per experiment
data/splits/      official train+val / test file lists and class names
data/imagenet_top1.csv   ImageNet numbers copied from timm's results table
results/          json/csv outputs of every experiment, tables.md
results/probes/   the fitted linear probes (used by predict.py)
figures/          plots used in this README
tests/
```

## Limitations

- One dataset. Flowers-102 is close to saturated for strong backbones, so the
  interesting differences are in the low-shot and 1k-only settings.
- Fixed 224 px input for every model. Some of these checkpoints were trained at
  other resolutions and crop ratios and might do a bit better with their own.
- My dev split has 4 images per class (408 total), so one dev image is 0.25%.
  Several C values tie on dev accuracy, which is part of why the selection rule
  has such a big effect on calibration.
- Fine-tuning used one recipe and one seed because each run takes about an
  hour on CPU. The few-shot results use five seeds; the full-data probes are
  deterministic given the fixed dev split.
- Only supervised pretraining. CLIP / DINOv2 weights were not reachable from
  the machine I ran this on; adding them is the obvious next step.

## References

- M.-E. Nilsback and A. Zisserman. Automated flower classification over a large number of classes. ICVGIP 2008.
- S. Kornblith, J. Shlens, Q. V. Le. Do Better ImageNet Models Transfer Better? CVPR 2019.
- R. Wightman, H. Touvron, H. Jégou. ResNet strikes back: An improved training procedure in timm. 2021.
- T. Ridnik, E. Ben-Baruch, A. Noy, L. Zelnik-Manor. ImageNet-21K Pretraining for the Masses. NeurIPS Datasets and Benchmarks 2021.
- C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. On Calibration of Modern Neural Networks. ICML 2017.
- Z. Liu et al. Swin Transformer: Hierarchical Vision Transformer using Shifted Windows. ICCV 2021.

## License

MIT. The Oxford Flowers images belong to their owners; this repo only ships
the split file lists, not the images.
