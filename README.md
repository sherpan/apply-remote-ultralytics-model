# apply-remote-ultralytics-model

A [FiftyOne plugin](https://docs.voxel51.com/plugins/index.html) that lets you run Ultralytics YOLO model inference (v8, v10, v11) directly from the FiftyOne App using weights stored in remote cloud storage (e.g. GCS, S3).

## What it does

This plugin adds an **Apply Ultralytics Model** button to the samples grid in the FiftyOne App. When clicked, it:

1. Opens a form where you select a remote `.pt` weights file using a file browser
2. Downloads the weights to the local machine at runtime
3. Loads the YOLO model and automatically targets the best available CUDA device (or falls back to CPU)
4. Runs inference on the current dataset view using `dataset.apply_model()`
5. Saves the resulting detections to a field of your choosing

This is particularly useful in team or cloud environments where model weights live in shared remote storage and you want to run inference without manually managing file downloads.

![apply-remote-model demo](assets/apply_remote_model.gif)

## Installation

```shell
fiftyone plugins download https://github.com/smehta73/apply-remote-ultralytics-model
```

Ensure the following dependencies are installed in your FiftyOne environment:

```shell
pip install ultralytics torch
```

## Usage

1. Open the FiftyOne App and load your dataset
2. Click the **Apply Ultralytics Model** button in the samples grid toolbar
3. Fill in the form:
   - **Detections field** — the sample field where predictions will be saved (e.g. `yolo_preds`)
   - **Model weights file** — browse to your remote `.pt` file
   - **Target CUDA device number** — optional, defaults to `cuda:0`
4. Run the operator. It supports both immediate and [delegated execution](https://docs.voxel51.com/plugins/using_plugins.html#delegated-operations)

Once predictions are saved to your dataset, you can take advantage of FiftyOne's [model evaluation](https://docs.voxel51.com/user_guide/evaluation.html) tools to compute metrics, analyze failure modes, and compare models — all directly in the App.

## Using your own model

### Your model is in the FiftyOne Model Zoo

If your model is available in the [FiftyOne Model Zoo](https://docs.voxel51.com/user_guide/model_zoo/index.html), inference is straightforward. `apply_model()` handles media downloading for you and is the quickest way to add predictions to your dataset:

```python
import fiftyone.zoo as foz

model = foz.load_zoo_model("your-model-name")
dataset.apply_model(model, label_field="predictions")
```

### Your model is not in the Model Zoo

No worries — use the following template to wire up your custom model. Adapt the three pipeline functions to match your model's input/output format:

```python
import fiftyone as fo
import torchvision.io as io


def pre_process(local_filepath: str):
    """Reads an image from disk and returns a preprocessed input tensor."""
    image_tensor = io.read_image(local_filepath)
    # Add your preprocessing here (resize, normalize, batch dim, etc.)
    input_tensor = image_tensor.unsqueeze(0).float() / 255.0
    return input_tensor


def inference(input_tensor):
    """Runs model inference on an input tensor and returns the raw output tensor."""
    # Replace with your actual model call
    output_tensor = model(input_tensor)
    return output_tensor


def post_process(output_tensor) -> fo.Classification:
    """Converts a raw output tensor into a FiftyOne label.

    Return type can be fo.Classification, fo.Detections, or fo.Keypoint
    depending on your model.
    """
    # --- Classification ---
    return fo.Classification(
        label=output_tensor["label"],
        confidence=output_tensor["confidence"],
    )

    # --- Detection (uncomment to use) ---
    # detections = []
    # for det in output_tensor["detections"]:
    #     detections.append(fo.Detection(
    #         label=det["label"],
    #         bounding_box=det["bbox"],  # [x, y, w, h] in relative coords
    #         confidence=det["confidence"],
    #     ))
    # return fo.Detections(detections=detections)

    # --- Keypoint (uncomment to use) ---
    # return fo.Keypoint(
    #     label=output_tensor["label"],
    #     points=output_tensor["points"],  # list of (x, y) in relative coords
    #     confidence=output_tensor["confidence"],
    # )


# ── Run pipeline ──────────────────────────────────────────────
dataset = fo.load_dataset("YOUR_DATASET")

with dataset.download_context():
    for sample in dataset.iter_samples(autosave=True):
        input_tensor = pre_process(sample.local_path)
        output_tensor = inference(input_tensor)
        sample["model_preds"] = post_process(output_tensor)
```

**Key points:**
- `pre_process` — load and prepare a single image for your model
- `inference` — call your model; swap in your actual model object/call here
- `post_process` — convert raw outputs to a FiftyOne label type (`fo.Classification`, `fo.Detections`, or `fo.Keypoint`)
- `dataset.download_context()` ensures remote media is available locally before processing
- `iter_samples(autosave=True)` automatically persists changes to each sample as you go
