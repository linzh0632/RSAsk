import csv
import time
import xml.etree.ElementTree as ET
from pathlib import Path
import torch
from PIL import Image
import matplotlib.pyplot as plt
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import plot_results, plot_mask, plot_bbox, COLORS

# about torch and cuda
print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
CUDA_VISIBLE_DEVICES = 0
device = torch.device(f"cuda:{CUDA_VISIBLE_DEVICES}" if torch.cuda.is_available() else "cpu")


# turn on tfloat32 for Ampere GPUs
# https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# set the paths
image_dir = Path("data/sam3_test/images")
annotation_dir = Path("data/sam3_test/annotations")
output_dir = Path("outputs/sam3_test")
output_dir.mkdir(parents=True, exist_ok=True)

# DIOR class -> SAM 3 text prompts. Use everyday English noun phrases, not DIOR's class names.
# Checked on 11.28 with 8 trainval images per class (outputs/sam3_prompt_check/summary.csv);
# the recall numbers below are at threshold 0.5, IoU >= 0.5.
prompts = {
    "storagetank": ["storage tank"],  # 62%; "oil tank" 14%
    "ship": ["ship", "boat", "ships"],  # "boat" finds 93%, "ship" 27%, "ships" 24%
    # works well
    "airplane": ["airplane"],  # 100%; also fires on wind turbines and their shadows
    "stadium": ["stadium"],  # 92%
    # works partly; threshold 0.35 finds noticeably more
    "vehicle": ["car", "truck"],  # 45% and 22% alone, 66% merged; "bus" found nothing
    "tenniscourt": ["tennis court"],  # 54%
    "basketballcourt": ["basketball court"],  # 53%, many false positives
    "chimney": ["smokestack", "chimney"],  # "smokestack" 38%, "chimney" 0%
    "groundtrackfield": ["running track"],  # 32%
    "harbor": ["dock", "harbor"],  # about 30%, many false positives
    # weak
    "bridge": ["bridge"],  # 14%
    "overpass": ["overpass"],  # 12%
    "windmill": ["wind turbine"],  # 13%; "windmill" found nothing
    "dam": ["dam"],  # 9%
    "baseballfield": ["baseball field"],  # boxes cover the whole field, DIOR boxes only the infield
    # large facilities: SAM 3 finds almost none, ask the vision LLM instead
    "airport": ["airport"],
    "golffield": ["golf course"],
    "trainstation": ["train station"],
    "Expressway-Service-area": ["highway service area"],
    "Expressway-toll-station": ["toll station"],
}

# set the confidence threshold for filtering predictions
"""default value is 0.5, you can adjust it based on your requirements. A higher threshold will result in fewer predictions, but they will be more accurate. A lower threshold will result in more predictions, but they may be less accurate."""
confidence_threshold = 0.5

def sync_cuda():
    torch.cuda.synchronize(device)

# count the number of ground truth objects in the annotation file
def count_ground_truth(xml_path, prompt):
    root = ET.parse(xml_path).getroot()
    return sum(
        (obj.findtext("name") or "").strip().casefold() == prompt.casefold()
        for obj in root.findall("object")
    )


# define a function to plot the results without labels
def plot_results_without_labels(image, results):
    plt.figure(figsize=(12, 8))
    plt.imshow(image)

    width, height = image.size
    for index in range(len(results["scores"])):
        color = COLORS[index % len(COLORS)]

        plot_mask(
            results["masks"][index].squeeze(0).cpu(),
            color=color,
        )
        plot_bbox(
            height,
            width,
            results["boxes"][index].cpu(),
            box_format="XYXY",
            relative_coords=False,
            color=color,
        )


# load the images
image_paths = sorted(
    path
    for path in image_dir.iterdir()
    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tiff", ".tif"}
)

# # load the model
model = build_sam3_image_model(checkpoint_path="weights/sam3/sam3.pt")
processor = Sam3Processor(model, confidence_threshold = confidence_threshold)

# prediction
with open(
    output_dir / "predictions.csv", "w", newline="", encoding="utf-8-sig"
) as file:
    writer = csv.writer(file)
    writer.writerow(
        [
            "image",
            "dior_class",
            "prompt",
            "detection_count",
            "ground_truth_count",
            "max_score",
            "min_score",
        ]
    )
    for image_path in image_paths:
        annotation_path = annotation_dir / (image_path.stem + ".xml")

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        with torch.autocast("cuda", dtype=torch.bfloat16):

            inference_state = processor.set_image(image)

            for dior_class, prompt_list in prompts.items():

                # count the number of ground truth objects in the annotation file
                ground_truth_count = count_ground_truth(annotation_path, dior_class)

                for prompt in prompt_list:
                    output = processor.set_text_prompt(prompt=prompt, state=inference_state)

                    # Get the scores
                    scores = output["scores"].detach().float().cpu().reshape(-1).tolist()

                    # save the result image
                    result_image_path = output_dir / f"{image_path.stem}_{prompt}.png"
                    plot_results_without_labels(image, inference_state)
                    # plot_results(image, inference_state)
                    plt.savefig(result_image_path, bbox_inches="tight")
                    plt.close()

                    max_score = max(scores) if scores else None
                    min_score = min(scores) if scores else None

                    # write the results to the CSV file
                    row = [
                        image_path.name,
                        dior_class,
                        prompt,
                        len(scores),
                        ground_truth_count,
                        max_score,
                        min_score,
                    ]
                    writer.writerow(row)

                    processor.reset_all_prompts(inference_state)

                    print(row)

