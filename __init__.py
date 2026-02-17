import os
from datetime import datetime
import torch
import fiftyone as fo
import fiftyone.operators as foo
import fiftyone.operators.types as types
import fiftyone.core.storage as fos


TRAIN_ROOT = '/tmp/yolo_train'
MODEL_ROOT = os.path.join(TRAIN_ROOT, 'models')
DATA_ROOT = os.path.join(TRAIN_ROOT, 'data')
PROJECT_ROOT = os.path.join(TRAIN_ROOT, 'projects')



#
# We assume you have ultralytics installed
#
#try:
#    from ultralytics import YOLO
#except ImportError:
#    raise ImportError(
#        "You must install ultralytics to use this plugin. "
#        "Add `ultralytics` to your plugin's requirements.txt."
#    )


class ApplyRemoteModel(foo.Operator):
    @property
    def config(self):
        """
        Defines how the FiftyOne App should display this operator (name,
        label, whether it shows in the operator browser, etc).
        """
        return foo.OperatorConfig(
            name="apply-remote-ultralytics-model",  # Must match what's in fiftyone.yml
            label="Run Ultralytics Model Inference",
            description="Run inference with an Ultralytics YOLO model (v8, v10, v11) on the current view using remotely stored weights",
            icon="input",           # Material UI icon, or path to custom icon
            allow_immediate_execution=True,
            allow_delegated_execution=True,
            default_choice_to_delegated=True,
        )

    def resolve_placement(self, ctx):
        """
        Optional convenience: place a button in the App so the user can
        click to open this operator's input form.
        """
        return types.Placement(
            types.Places.SAMPLES_GRID_SECONDARY_ACTIONS,
            types.Button(
                label="Apply Ultralytics model",
                icon="input",
                prompt=True,  # always show the operator's input prompt
            ),
        )

    def resolve_input(self, ctx):
        """
        Collect the inputs we need from the user. This defines the form
        that appears in the FiftyOne App when the operator is invoked.
        """
        inputs = types.Object()
        
        inputs.view_target(ctx)

        inputs.str(
            'det_field',
            required=True,
            label='Detections field',
        )

        # 1) File input for YOLO model weights
        file_explorer = types.FileExplorerView(
            choose_dir=False,
            button_label="Choose Ultralytics model file",
            default_path="gs://voxel51-test/sid/models/",
        )
        inputs.file(
            "weights_path",
            required=True,
            label="Model weights file",
            description="Choose Ultralytics YOLO *.pt weights file (v8, v10, or v11)",
            view=file_explorer,
        )

        # 2) CUDA target device
        inputs.int(
            "target_device_index",
            default=0,
            required=False,
            description='CUDA Device number to train on. Optional, defaults to device cuda:0',
            label="Target CUDA device number"
        )

        return types.Property(
            inputs,
            view=types.View(label="Run YOLO Inference"),
        )

    def execute(self, ctx):
        """
        """
        
        from ultralytics import YOLO

        det_field = ctx.params["det_field"]
        weights_path_input = ctx.params["weights_path"]
        target_device_index = ctx.params["target_device_index"]

        target_view = ctx.target_view()

        # Extract the actual file path from the file input dict
        if isinstance(weights_path_input, dict):
            weights_path = weights_path_input.get("absolute_path") or weights_path_input.get("path")
        else:
            weights_path = weights_path_input

        # --- Step 1: Load the YOLO model weights ---
        local_weights_path = os.path.join(MODEL_ROOT, os.path.basename(weights_path))
        fos.copy_file(weights_path, local_weights_path)
        #model = self._try_load_model(local_weights_path)
        str = f'Model downloaded to: {local_weights_path}'
        ctx.log(str)
        print(str)

        cuda_device_count = torch.cuda.device_count()
        ctx.log(f"Number of CUDA devices found: {cuda_device_count}")

        model = YOLO(local_weights_path)

        if cuda_device_count == 0:
            # No GPU available, use CPU
            ctx.log("No CUDA devices found, using CPU")
            model.to("cpu")
        elif cuda_device_count > 1 and target_device_index < cuda_device_count:
            # Multiple GPUs available, use specified device
            target_device = f"cuda:{target_device_index}"
            model.to(target_device)
            ctx.log(f"Using CUDA device: {target_device}")
        else:
            # Use default GPU
            model.to("cuda:0")
            ctx.log("Using CUDA device: cuda:0")

        target_view.apply_model(model, label_field=det_field)

        print("Ending inference")

        #ctx.set_progress(progress=1.0, label="Done!")
        return {
            "status": "success",
            "cuda_device_count": cuda_device_count
        }

    def resolve_output(self, ctx):
        """
        Display any final outputs in the App after training completes.
        """
        outputs = types.Object()
        outputs.str(
            "status",
            label="Finetuning status",
        )

        outputs.str(
            "cuda_device_count",
            label="Number of CUDA devices"
        )
        return types.Property(
            outputs,
            view=types.View(label="Finetune Results"),
        )

def register(plugin):
    """
    Called by FiftyOne to discover and register your plugin’s operators/panels.
    """
    plugin.register(ApplyRemoteModel)
