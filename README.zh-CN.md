# CoAli 花样跳绳动作识别与计数

[English](README.md)

本项目实现八类花样跳绳动作识别、人体姿态估计、跟踪计数和辅助评分。训练脚本对应独立实验工程的 120 轮配置。仓库只提供程序、配置和测试，不包含运动员影像、标注、权重及实验数据表。

## 环境检查

在独立 Python 环境中安装适合本机的 PyTorch 和 torchvision，然后在仓库根目录运行以下命令。界面需要 Tkinter，命令行计数无需桌面环境。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## 训练与评估

将 [数据模板](configs/data.example.yaml) 复制到 `dataset/data.yaml`。在同级的 `images` 和 `labels` 下分别建立 `train`、`val`、`test` 子目录。每个标签行包含类别编号、归一化人体框和 17 个带可见性标记的关键点，共 56 个值。类别编号从 0 开始，以模板为准。

| 组别 | 模型 | CA | 框回归损失 |
| --- | --- | --- | --- |
| A | YOLOv8n-pose | 关闭 | CIoU |
| B | YOLOv8n-pose | 开启 | CIoU |
| C | YOLOv8n-pose | 关闭 | WIoU v1 |
| D | CoAli | 开启 | WIoU v1 |
| E | YOLOv8s-pose | 关闭 | CIoU |
| F | YOLO11n-pose | 关闭 | CIoU |
| G | YOLO11s-pose | 关闭 | CIoU |

A 至 D 组使用 `weights/yolov8n-pose.pt` 预训练权重。E、F、G 组需要各自对应的原版姿态权重。D 组在 SPPF 后加入残差系数为 0.5 的坐标注意力，WIoU v1 仅用于训练时的框回归。原工程基于改动过的 Ultralytics 8.3.248，整理版通过 8.3.252 的接口加载扩展模块。

```bash
python train.py --group D --data dataset/data.yaml --device 0
python evaluate.py --weights runs/D/weights/best.pt --data dataset/data.yaml --split test --device 0
```

训练默认使用 640 输入尺寸、16 张一批、SGD 和随机种子 0。程序按验证集人体框 mAP@0.5:0.95 选择权重。重复训练会生成新目录，请以实际打印的权重路径为准。没有显卡时可使用 `--device cpu`。

## 视频计数和评分界面

```bash
python count_video.py --weights runs/D/weights/best.pt --video routine.mp4 --output runs/routine.json
python gui.py --weights runs/D/weights/best.pt
```

界面中先点 **Load Video**，再点 **Start Scoring**。系统按轨迹统计动作段，连续执行同一动作可能只计为一段。切换动作需要连续 5 帧确认，多数动作的有效时长为 10 帧，基础跳、交替脚跳和勾脚跳要求 20 帧。输出记录包含轨迹编号、类别和帧区间，起点计入，终点不计入。

默认使用标准 BoT-SORT，命令行可加 `--tracker bytetrack`。关键点用于姿态显示，当前跟踪器未加入额外的关键点相似度代价。界面的完成质量与扣分由人工输入，示例难度系数见 [计数模块](coali/counting.py)。

代码沿用 [AGPL-3.0](LICENSE) 许可。
