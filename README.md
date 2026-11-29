# tillscope: can the camera check the checkout with catalog photos only?

🌐 **English** · [Português (Brasil)](README.pt-BR.md)

**One camera above the checkout. 200 products. No training.**
The camera finds every item, names it by comparing it with catalog photos, and checks it against what the customer scanned.

> A personal study by **Claudio Escudero** ([claudioescudero.com](https://claudioescudero.com) · [linkedin.com/in/claudioescudero](https://www.linkedin.com/in/claudioescudero/)). It is not a product or a library.

<p align="center"><img src="docs/media/hero.jpg" width="820" alt="A checkout with 19 products, each boxed and named, next to the catalog photos of the products they were named as"></p>
<sub>A hard test checkout read right: 19 products, no training. Right: what the camera saw and a catalog photo of the product it named. Images: RPC dataset, CC BY-NC-SA 4.0.</sub>

## In short

**The question.** Self-checkouts usually need a detector trained on thousands of checkout photos. What if a store only had its **catalog photos**? Can open-source models do the job with no training?

- ✅ **As a check on the self-checkout, it works.** The customer scans; the camera looks for anything that was not scanned. It caught **89% of unpaid items** with a false alarm on **5%** of honest purchases.
- ✅ It names **90% of the products** right, with no training on checkout photos.
- ❌ **Reading the whole bill alone is still hard.** One wrong item spoils the bill: it was fully right on **22%** of the 300 test checkouts. If an attendant looks at the 1 or 2 items the camera is least sure of, that rises to **39%**.

**Words used here:** a **checkout** is one photo of the counter from above, with 3 to 20 products. A **bounding box** is the rectangle the detector draws around each product. The **scanned items** are what the customer ran past the self-checkout scanner. A **bill right** (cAcc, the RPC benchmark's main score) means every product found and named, nothing extra. **Validation** (90 checkouts) is used to pick the models and the cut-off points, such as how sure the camera must be to not call the attendant. **Test** (300 other checkouts, never used for those choices) measures the results shown here.

## How it works

```mermaid
flowchart LR
    T["Checkout photo"] --> D["MM-Grounding-DINO<br/>'a product', 'a bottle', ..."]
    D --> E["DINOv2 448 + SigLIP 2<br/>vectors of each crop"]
    K["Catalog photos<br/>4 rotations each"] --> E2["DINOv2 448 + SigLIP 2<br/>vectors"]
    E --> M["most similar product"]
    E2 --> M
    M --> R["clean-up rules"]
    R --> B["the bill"]
    B --> V["check against<br/>the scanned items"]
```

1. **Find.** MM-Grounding-DINO finds objects from 8 text prompts ("a product", "a bottle", "a box"...). It is taught nothing about these products.
2. **Name.** Each crop becomes two vectors (DINOv2 at 448 px, SigLIP 2 at 384 px) and gets the name of the most similar catalog photo. The gap between the best and second-best product is the **margin**: small means unsure.
3. **Clean up.** The detector sometimes gets it wrong, and three rules fix that:
   - **Group:** a bounding box holding 2 or more bounding boxes the detector is surer of covers several products at once, and is dropped.
   - **Piece:** a less sure bounding box inside another with the same name is only part of that product (a bottle's label, for example), and is dropped. With another name it stays: it is a product on top of another.
   - **Double:** two bounding boxes with the same name that overlap a lot count as one product.
4. **Bill and check.** Count the names. Unsure items go to the attendant. Piled-up products (a bounding box 90% inside another) make the camera ask to spread them out. With the scanned items, anything they cannot explain raises an alarm.

## Checking the self-checkout

The camera does not read the whole bill here. It only answers: **is there anything on the checkout that was not scanned?** That is easier: a product hidden under another but scanned does no harm, and the camera only has to compare each item with the 10 to 15 scanned items, not with 200 products.

**How it was tested.** RPC has no scan records, so they were simulated for the 300 test checkouts, in three kinds of purchase:

- **honest** (300): everything on the counter was scanned;
- **item not scanned** (1,998): one product was left out;
- **item switched** (1,998): one product was scanned as another, from another group (ticket switching).

**How the alarm works.** The camera gives each purchase a suspicion score. Above a cut-off point, the alarm goes off and an attendant comes to check. That point is a trade-off: the lower it is, the more fraud the camera catches, but the more honest customers it stops for nothing.

| Honest purchases stopped for nothing | Items not scanned, caught | Items switched, caught |
|---|---|---|
| 1 in 100 (1%) | 21% | 17% |
| **1 in 20 (5%)** | **89%** | **88%** |
| 1 in 10 (10%) | 91% | 91% |

Reading the highlighted row: if the store accepts stopping 1 in 20 honest customers for nothing, the camera catches almost 9 in 10 unpaid items. Wanting fewer false alarms costs a lot: at 1 in 100, it catches only 1 in 5.

<p align="center"><img src="docs/media/verify.png" width="600" alt="Line chart: unpaid items caught against the share of honest purchases that set off the alarm. Both lines climb fast up to 5%, where the camera catches 89%, then barely change"></p>
<sub>The same trade-off for every cut-off point. Across, the share of honest purchases that set off the alarm; up, the share of unpaid items the camera catches. The lines climb fast up to 5% and then barely change: stopping more honest customers does not help much.</sub>

- **It holds up in crowded checkouts:** 94% caught on easy ones, 88% on hard ones.
- **False alarms come from detection:** a piece of a pack or a product counted twice looks like "something that was not scanned". With a perfect detector, at 1 in 20 it would catch 100% of items not scanned and 96% of items switched.

> The cut-off points in the table were tuned on the test checkouts themselves, to show the trade-off exactly. A store would have to pick the point beforehand. Picked on the 90 validation checkouts, the point aimed at 1 in 20 stopped 8.3% of honest purchases (about 1 in 12) and caught 90% of unpaid items: 90 checkouts are too few to set the point precisely.

## Reading the whole bill

The harder job: the camera reads the whole bill by itself. 300 test checkouts, 100 per clutter level (by item count: easy ≤ 10, medium 11–15, hard ≥ 16), 3,899 products.

| | easy | medium | hard | all |
|---|---|---|---|---|
| Products found by the detector | 97.8% | 96.7% | 94.7% | 96.0% |
| Products named right | 90.4% | 90.2% | 88.7% | 89.6% |
| **Whole bill right** | **27%** | **22%** | **17%** | **22%** |
| Whole bill right, if every bounding box were perfect | 57% | 40% | 25% | 41% |
| Whole bill right, after the attendant (1.3 items per checkout) | 51% | 37% | 30% | 39% |

<p align="center"><img src="docs/media/levels.png" width="720" alt="Bar chart: checkouts with the whole bill right by clutter level, without and with the attendant"></p>

**Why bills go wrong** (234 wrong bills): a product was **missed**, usually under another one (98); an **extra bounding box**, a piece or a double (82); all bounding boxes right but **one wrong name** (54), most often a look-alike of the same brand, like milk #97 read as #98.

<p align="center"><img src="docs/media/mistakes.jpg" width="560" alt="A checkout with mistakes: tissue packs of one brand named as a look-alike variant, a bounding box over two packs and small pieces counted as products, a snack bag and a bottle partly under other products missed"></p>
<sub>Cyan: right. Amber: wrong name, or a bounding box that is not a product. Red dashed: a product the camera missed.</sub>

**"Please spread the products."** When products are piled up, the camera asks to spread them out instead of reading the bill. It accepts 55% of the (deliberately crowded) RPC checkouts, and on those the bill is right 58% of the time after the attendant.

## Choosing the models

**The detector.** Same vectors and rules, each tuned on validation:

| Detector | Products found | Extra bounding boxes per checkout | Whole bill right | Unpaid items caught at 5% false alarms |
|---|---|---|---|---|
| **MM-Grounding-DINO large** | **96.0%** | **0.74** | **22%** | **89% / 88%** |
| Grounding DINO base | 94.3% | 1.24 | 16% | 72% / 70% |
| OWLv2 base | 92.4% | 2.53 | 13% | 37% / 32% |
| LLMDet large | 84.9% | 0.86 | 9% | 75% / 74% |

The detector matters most for checking the scanned items, because every extra bounding box looks like an unscanned item.

**The vectors.** Products named right on the test checkouts, given the correct bounding boxes:

| Vectors | 12 catalog photos per product | Whole catalog (~270 per product) |
|---|---|---|
| DINOv2 base, 448 px | 66.5% | 71.4% |
| CLIP ViT-L/14-336 | 76.8% | 83.4% |
| SigLIP 2 so400m, 384 px | 87.6% | 91.1% |
| **DINOv2 448 + SigLIP 2** | 89.8% | **92.0%** |

- **SigLIP 2 is the best single model.** A studio catalog and a checkout are different scenes, and models trained on image–text pairs cope better with that than DINOv2. The pair beats either one alone.
- **Resolution mattered, size did not:** DINOv2 224 → 448 px gained 7 points; the giant versions of DINOv2 and SigLIP 2 gained nothing.
- **More catalog photos help** (1 per product → 31%, 12 → 90%, all → 92%), and **the top camera is not the best**: a bottle stands up on the turntable, so from the top it is just a cap. The 45° camera alone gets 90%.

<p align="center">
  <img src="docs/media/views.png" width="420" alt="Products named right against catalog photos per product: 31% with 1, 92% with all">
  <img src="docs/media/cameras.png" width="420" alt="Products named right by catalog camera: all 92%, 45 degrees 90%, 30 degrees 85%, side 70%, top 68%">
</p>

## What went wrong along the way

| Problem | What was done |
|---|---|
| The plan assumed side views only, but one RPC catalog camera looks from the top | It became a test: the top camera alone is worse than the 45° one |
| DINOv2 alone named only 59% of products | SigLIP 2, 448 px, the pair and the whole catalog: 92% |
| The detector boxed pieces and groups of products | The "group" and "piece" clean-up rules |
| One missed product ruins the whole bill (22% right) | The camera asks to spread the products, and the study measures the easier job: checking the scanned items |
| A threshold aimed at 5% false alarms on validation gave 8.3% on test | Too few honest checkouts on validation; the README shows both |
| The Hugging Face rows API answered 429 after a burst of downloads | One request every 0.4 s, with the Hugging Face token |

## The data

[RPC, Retail Product Checkout](https://rpc-dataset.github.io/) ([arXiv 1901.07249](https://arxiv.org/abs/1901.07249)), CC BY-NC-SA 4.0, from the free Hugging Face copy [`benjamintli/retail-product-checkout`](https://huggingface.co/datasets/benjamintli/retail-product-checkout). 200 products in 17 groups, photographed on a turntable by four cameras (53,739 catalog photos) and dropped on an 80 × 80 cm white board, seen from above (30,000 checkouts, each product labeled).

The study uses 2,400 catalog photos (12 per product, 3 per camera) and 390 checkouts (90 validation, 300 test), about 0.4 GB, plus the whole catalog (9.2 GB, read on Kaggle). The Hugging Face copy has no clutter level, so levels come from the item count; each basket was photographed two or three times, so the sample keeps one photo per basket. Product names are anonymous (`35_instant_drink`), hence the numbers in the images.

## The models

All off the shelf; none was trained or fine-tuned for this study.

| Model | Job |
|---|---|
| **MM-Grounding-DINO** large ([`openmmlab-community/mm_grounding_dino_large_all`](https://huggingface.co/openmmlab-community/mm_grounding_dino_large_all)) | Find every product from text prompts |
| **DINOv2** base ([`facebook/dinov2-base`](https://huggingface.co/facebook/dinov2-base)), at 448 px | Vectors that see visual detail |
| **SigLIP 2** so400m ([`google/siglip2-so400m-patch16-384`](https://huggingface.co/google/siglip2-so400m-patch16-384)) | Vectors that see what the object is |
| Compared | OWLv2 ([`google/owlv2-base-patch16-ensemble`](https://huggingface.co/google/owlv2-base-patch16-ensemble)), Grounding DINO ([`IDEA-Research/grounding-dino-base`](https://huggingface.co/IDEA-Research/grounding-dino-base)), LLMDet ([`iSEE-Laboratory/llmdet_large`](https://huggingface.co/iSEE-Laboratory/llmdet_large)); DINOv2 large and giant, CLIP ViT-B/32 and ViT-L/14-336, SigLIP 2 giant |

## How to reproduce

Linux or macOS, Python 3.12 and [uv](https://docs.astral.sh/uv/). Detection and vectors want a GPU; the rest runs on a CPU.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

python scripts/01_fetch.py index      # labels of all 83,739 rows (~45 min, paced)
python scripts/01_fetch.py select     # 12 catalog photos per product, 390 checkouts
python scripts/01_fetch.py download   # the photos, ~0.4 GB (~40 min, paced)

python scripts/02_detect.py                              # MM-Grounding-DINO (T4: 1.8 s per checkout)
python scripts/03_embed.py dinov2-448 siglip2-384        # vectors of every crop (T4: ~45 min)
python scripts/03b_embed_full_catalog.py dinov2-448      # the whole catalog (T4: 99 min)
python scripts/03b_embed_full_catalog.py siglip2-384     # (T4: 199 min)
python scripts/04_recognize.py                           # every choice, on validation
python scripts/05_evaluate.py                            # reading the bill, on test
python scripts/07_verify.py                              # checking the scanned items, on test
python scripts/06_figures.py                             # the images of this README
```

- **Other detectors:** set `TILLSCOPE_DETECTOR` to `owlv2`, `grounding-dino` or `llmdet` and run steps 2 to 5 and 7; their files get a suffix, e.g. `results_test_owlv2.json`.
- Models download on first use: MM-Grounding-DINO 1.4 GB, DINOv2 0.35 GB, SigLIP 2 4.5 GB. Step 3b reads the catalog Parquet files (9.2 GB) one at a time and needs `pyarrow`.
- **On a free Kaggle GPU:** [`scripts/kaggle/run_on_kaggle.py`](scripts/kaggle/run_on_kaggle.py) runs steps 2 and 3 in a private notebook on a T4 and downloads the outputs (options: model names, `--full <model>`, `--detect <detector ...>`). That is how this study ran them; steps 4 to 7 ran on a laptop CPU.

## Try it on your own photos

[`scripts/tillscope.py`](scripts/tillscope.py) runs the pipeline on your own catalog (one folder per product, a few photos each; 45° helps most) and checkout photos:

```bash
python scripts/tillscope.py build-catalog my_catalog/ --out my_catalog.npz
python scripts/tillscope.py check checkout.jpg --catalog my_catalog.npz --expect scanned.txt --out checked.jpg
```

It lists the products, flags differences with the scanned items (`! on the checkout but not rung up: 1 x 107_milk`), draws unsure items in amber and asks to spread piled-up products.

## Repository layout

```
scripts/
  01_fetch.py … 07_verify.py   the study, one step each, parameters at the top
  03b_embed_full_catalog.py    vectors of the whole catalog (GPU)
  tray.py                      naming, clean-up rules, bill and matching (shared)
  tillscope.py                 use it on your own photos
  kaggle/                      optional: steps 2 and 3 on a Kaggle GPU
docs/media/                    the images in this README
```

## Limitations

- **One dataset:** 200 Chinese products, one camera, a white board and studio catalog photos. A real store has other light, other counters and thousands of products.
- **A sample:** 300 test checkouts, with levels binned by item count.
- **Simulated scan records and attendant:** one item left off or switched per case, always to another group. Real fraud can be different (several items, a look-alike of the same group).
- **The spread rule is measured, not acted on:** RPC cannot rearrange a checkout.
- **Hardware:** detection and the vectors want a GPU (about 5 h on a T4 for the whole catalog).

## Credits and licenses

- **Code:** © 2026 Claudio Escudero, [CC BY-NC 4.0](LICENSE), non-commercial use only.
- **Data:** [RPC](https://rpc-dataset.github.io/) (Wei, Cui, Yang, Wang and Liu, *RPC: A Large-Scale Retail Product Checkout Dataset*, 2019), CC BY-NC-SA 4.0, through the Hugging Face copy by `benjamintli`. The images in `docs/media/` are adapted from RPC and stay CC BY-NC-SA 4.0.
- **Models:** MM-Grounding-DINO (Zhao et al., *An Open and Comprehensive Pipeline for Unified Object Grounding and Detection*, 2024), DINOv2 (Oquab et al., 2023) and SigLIP 2 (Tschannen et al., 2025); compared: OWLv2 (Minderer, Gritsenko and Houlsby, NeurIPS 2023), Grounding DINO (Liu et al., 2023), LLMDet (Fu et al., CVPR 2025), all Apache-2.0, and CLIP (Radford et al., 2021, MIT); all through 🤗 Transformers. Weights are downloaded from their authors, not redistributed.
- **Sister study:** [skuscope](https://github.com/escudero/skuscope), the same "find, then name by catalog photos" idea on store shelves.
