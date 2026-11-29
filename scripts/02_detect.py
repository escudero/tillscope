"""Step 2: find every product on each checkout photo, zero-shot: text prompts, no training.

The detector comes from TILLSCOPE_DETECTOR (default: mm-gdino, the study's main run):
  mm-gdino         openmmlab-community/mm_grounding_dino_large_all
  owlv2            google/owlv2-base-patch16-ensemble
  grounding-dino   IDEA-Research/grounding-dino-base
  llmdet           iSEE-Laboratory/llmdet_large

Writes data/output/detections.json (main detector) or detections_<detector>.json:
{split: {offset: [[x, y, w, h, score], ...]}}. Boxes are kept with a low score floor; step 4
decides which ones count.

  python scripts/02_detect.py
  TILLSCOPE_DETECTOR=owlv2 python scripts/02_detect.py
"""
import json
import time

import torch
from PIL import Image
from torchvision.ops import nms

from common import DETECTOR, SELECTION, TRAYS, out_file, write_json

# --- parameters -------------------------------------------------------------------------------
DETECTORS = {
    "owlv2": "google/owlv2-base-patch16-ensemble",
    "grounding-dino": "IDEA-Research/grounding-dino-base",
    "mm-gdino": "openmmlab-community/mm_grounding_dino_large_all",
    "llmdet": "iSEE-Laboratory/llmdet_large",
}
PROMPTS = ["a product", "a package", "a bottle", "a box", "a bag", "a cup",
           "a chocolate bar", "a can"]
SCORE_FLOOR = 0.10          # keep weak boxes too; the threshold is tuned on validation in step 4
NMS_IOU = 0.5               # across prompts: one box per object
AREA = (0.002, 0.25)        # drop boxes smaller/larger than this fraction of the photo
# -----------------------------------------------------------------------------------------------


class Detector:
    def __init__(self, name, device):
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                                  Owlv2ForObjectDetection, Owlv2Processor)
        repo, self.device, self.owl = DETECTORS[name], device, name == "owlv2"
        if self.owl:
            self.proc = Owlv2Processor.from_pretrained(repo)
            self.model = Owlv2ForObjectDetection.from_pretrained(repo)
        else:
            self.proc = AutoProcessor.from_pretrained(repo)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(repo)
        self.model = self.model.to(device).eval()

    @torch.no_grad()
    def __call__(self, img):
        inputs = self.proc(text=[PROMPTS], images=img, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        if self.owl:  # the processor pads the photo to a square before resizing
            side = max(img.size)
            res = self.proc.post_process_grounded_object_detection(
                outputs=out, threshold=SCORE_FLOOR, target_sizes=torch.tensor([[side, side]]))[0]
        else:
            res = self.proc.post_process_grounded_object_detection(
                out, inputs.input_ids, threshold=SCORE_FLOOR, text_threshold=SCORE_FLOOR,
                target_sizes=[img.size[::-1]])[0]
        keep = nms(res["boxes"].float(), res["scores"].float(), NMS_IOU)
        area_img = img.size[0] * img.size[1]
        dets = []
        for (x1, y1, x2, y2), s in zip(res["boxes"][keep].tolist(), res["scores"][keep].tolist()):
            a = (x2 - x1) * (y2 - y1)
            if AREA[0] * area_img < a < AREA[1] * area_img:
                dets.append([round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1),
                             round(s, 4)])
        return dets


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    detect = Detector(DETECTOR, device)
    sel = json.loads(SELECTION.read_text())
    path = out_file("detections")
    result = json.loads(path.read_text()) if path.exists() else {}
    t0, n = time.time(), 0
    for split, levels in sel["trays"].items():
        result.setdefault(split, {})
        for offs in levels.values():
            for off in offs:
                if str(off) in result[split]:
                    continue
                img = Image.open(TRAYS / split / f"{off}.jpg").convert("RGB")
                result[split][str(off)] = detect(img)
                n += 1
                if n % 20 == 0:
                    write_json(path, result)
                    print(f"{n} checkouts, {(time.time() - t0) / n:.2f} s each", flush=True)
    write_json(path, result)
    print(f"done: {n} checkouts with {DETECTOR} on {device}, "
          f"{(time.time() - t0) / max(n, 1):.2f} s each")


if __name__ == "__main__":
    main()
