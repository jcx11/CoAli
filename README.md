# CoAli

[中文使用说明](README.zh-CN.md)

Coordinated Attention and Alignment (CoAli) recognizes eight freestyle rope skipping actions. The model predicts a person box, an action label and 17 body keypoints per detection. A tracker links observations across frames. A state machine counts sustained action segments for each athlete.

This is a portable reference implementation of the eight-class experiment. It includes training, box and pose evaluation, video counting and a Tkinter review interface. Athlete recordings, labels, trained weights and research logs are excluded. The tests run without a dataset or a pretrained model.

## Install and test

Use a clean Python environment with a compatible PyTorch and torchvision pair. The local checks used Python 3.9, PyTorch 2.8 and Ultralytics 8.3.252. Use a desktop Python installation with Tk for the optional interface.

```bash
git clone https://github.com/jcx11/CoAli.git
cd CoAli
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Experiments

| Group | Base pose model | Residual coordinate attention | Box regression |
| --- | --- | --- | --- |
| A | YOLOv8n | Off | CIoU |
| B | YOLOv8n | On | CIoU |
| C | YOLOv8n | Off | WIoU v1 |
| **D** | **YOLOv8n** | **On** | **WIoU v1** |
| E | YOLOv8s | Off | CIoU |
| F | YOLO11n | Off | CIoU |
| G | YOLO11s | Off | CIoU |

[Coordinate attention](coali/attention.py) follows SPPF. The residual blend is `x + 0.5 * (CA(x) - x)` during training and inference. [The model builder](coali/model.py) transfers compatible pretrained tensors before inserting layer 10. It routes the three pose inputs from layers 16, 19 and 22. Use the supplied training script to resolve the custom layer in [the architecture](configs/coali.yaml).

WIoU v1 multiplies the IoU loss by an exponential function of the squared center distance divided by the detached squared enclosing diagonal. Only the bounding box term changes. The pose, classification and distribution focal losses retain their Ultralytics implementations.

## Prepare data and train

Copy [data.example.yaml](configs/data.example.yaml) to `dataset/data.yaml`. Keep its class order. Use one YOLO pose label row per person with 56 values: the zero-based action ID, four normalized box coordinates and 17 triples of normalized x, normalized y and visibility. Each label file must share its image's stem.

```text
dataset/
  data.yaml
  images/{train,val,test}/
  labels/{train,val,test}/
weights/
  yolov8n-pose.pt
```

Place trusted stock pose weights in `weights/`. A–D share `yolov8n-pose.pt`. E, F and G use `yolov8s-pose.pt`, `yolo11n-pose.pt` and `yolo11s-pose.pt` respectively. Reserve the test set for evaluation. Split source recordings before augmentation and keep variants of each frame together.

```bash
python train.py --group D --data dataset/data.yaml --device 0 --cache
python evaluate.py --weights runs/D/weights/best.pt --data dataset/data.yaml --split val --device 0
python evaluate.py --weights runs/D/weights/best.pt --data dataset/data.yaml --split test --device 0
```

Default training uses 120 epochs, 640-pixel inputs, batch size 16, SGD and seed 0. Horizontal and vertical flips are disabled. The trainer selects the checkpoint by validation box mAP at IoU 0.50–0.95. Repeat runs receive distinct output folders. Use the checkpoint path printed at the end of training. For CPU execution pass `--device cpu` and omit `--cache` if memory is limited.

## Video analysis

Use a trained eight-class pose checkpoint. The loader also recognizes the original `ultralytics.nn.Attmodules.CA` module path. Load only trusted checkpoints.

```bash
python count_video.py --weights runs/D/weights/best.pt --video routine.mp4 --tracker botsort --output runs/routine.json
python gui.py --weights runs/D/weights/best.pt
```

The video tools default to CPU. Set `--device 0` for a single GPU. Select `--tracker bytetrack` for the alternative tracker in the CLI. Both use the standard Ultralytics association rules. The pose head supplies visual keypoints. This implementation has no separate keypoint similarity term in the matching cost.

A switch requires five consecutive predictions of a new class. A confirmed action segment must span at least 10 frames, or 20 for `feet_together_jump`, `alternating_feet_jump` and `hook_step_jump`. A gap resets pending switch confirmation. Duration uses the frame span of a track, including brief internal gaps. At the end, each track closes at its own last observation. Consecutive jumps of the same class can form one segment.

JSON contains aggregate counts and track-specific intervals with zero-based inclusive starts and exclusive stops. Choose an unused output filename. Optional `--quality 0.85 --penalty 0.5` applies the example coefficients in [counting.py](coali/counting.py). The interface uses manual quality and deduction inputs. These coefficients are editable demonstration values.

## Source and license

The original experiments used a modified Ultralytics 8.3.248 tree. This release uses [Ultralytics](https://github.com/ultralytics/ultralytics) 8.3.252 as a dependency and keeps the custom code in this repository. The model configuration, box loss and trainer adapt upstream code. See the [AGPL-3.0 license](LICENSE).
