# Collaborative Map-based and Route-based Policy Learning for Continuous Vision-and-Language Navigation

This repository is the official implementation of: Collaborative Map-based and Route-based Policy Learning for Continuous Vision-and-Language Navigation

> Vision-and-Language Navigation in Continuous Environments (VLN-CE) requires agents to follow language instructions to reach targets in unseen 3D environments, demanding both spatial reasoning and procedural alignment during cross-modal planning. Existing methods typically emphasize only one of these abilities: map-based policies support spatial reasoning via graph representations, while route-based policies favor procedural alignment by matching sequential observations with instructions. Studied in isolation, such policies limit effective planning in complex scenes. Inspired by human navigation, we propose a collaborative policy learning framework that integrates both capabilities. Our framework comprises Spatio-Procedural Topological Mapping to build a multiplex graph, Dual-Stream Encoding for parallel cross-modal reasoning, and Hierarchical Policy Integration that fuses the two policies at feature and logit levels. Extensive experiments on VLN-CE benchmarks demonstrate the effectiveness of our approach.

![Model Architecture](img/Model.jpg)

## TODO

- [x] Release evaluation model checkpoints and evaluation code for CoMaR<sub>ETPNav</sub>.
- [x] Release evaluation model checkpoints and evaluation code for CoMaR<sub>g3D-LF</sub>.
- [ ] Release training pipeline and training code for CoMaR<sub>ETPNav</sub>.
- [ ] Release training pipeline and training code for CoMaR<sub>g3D-LF</sub>.
- [x] Release real-world deployment code on the Unitree robot dog.


## Requirements

To set up the conda environment, please follow the guidelines provided by the baseline methods: [ETPNav](https://github.com/MarSaKi/ETPNav) and [g3D-LF](https://github.com/MrZihan/g3D-LF). Configuring the environment for these baselines is sufficient to meet all the requirements for CoMaR; no additional dependencies are needed. For your convenience, we also provide a ready-to-use environment configuration file: `env.yml`.Specifically, the environment setup process of the baselines is as follows:

#### 1. Install Habitat Simulator:
Follow the installation instructions from [ETPNav](https://github.com/MarSaKi/ETPNav) or the original [VLN-CE](https://github.com/jacobkrantz/VLN-CE) repository.

#### 2. Install `torch_kdtree` (Required for g3D-LF):
For K-nearest feature search in g3D-LF, install `torch_kdtree` from the [official repository](https://github.com/thomgrand/torch_kdtree):
```bash
git clone [https://github.com/thomgrand/torch_kdtree](https://github.com/thomgrand/torch_kdtree)
cd torch_kdtree
git submodule init
git submodule update

export CUDA_HOME=$CONDA_PREFIX CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11 CUDAHOSTCXX=/usr/bin/g++-11 CPLUS_INCLUDE_PATH=$CONDA_PREFIX/include
pip install . --no-build-isolation
```

#### 3. Install `tinycudann` (Required for g3D-LF):
For faster multi-layer perceptrons (MLPs) in g3D-LF, install `tinycudann` from [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn):

```bash
export CUDA_HOME=$CONDA_PREFIX TCNN_CUDA_ARCHITECTURES=80 CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11 CUDAHOSTCXX=/usr/bin/g++-11 MAX_JOBS=2
pip3 install git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch --no-build-isolation

```

#### 4. Download Models

All CoMaR-specific weights are hosted on [Google Drive](https://drive.google.com/drive/folders/1WDvmWeZ6c4uPqaGEGufvSfigFh7che4u?usp=drive_link). The `3dff.pth` 3D feature-field weights are **not** in that Drive folder; fetch them from the [g3D-LF Hugging Face dataset](https://huggingface.co/datasets/MrZihanWang/g3D-LF). CLIP weights come from OpenAI.

Set a local root directory first (used by the commands below):

```bash
export MODEL_ROOT="${HOME}/deployment"
mkdir -p "$MODEL_ROOT/pretrained"
```

##### 4.1 CoMaR checkpoints and BERT configs (Google Drive)

Download the full release folder (`pretrained/`, `bert_config/`, and evaluation checkpoints):

```bash
pip install -U gdown

gdown --folder "https://drive.google.com/drive/folders/1WDvmWeZ6c4uPqaGEGufvSfigFh7che4u" -O "$MODEL_ROOT"
```

Expected layout after download:

```text
$MODEL_ROOT/
├── bert_config/
│   ├── bert-base-uncased/          # R2R tokenizer & BERT config
│   └── xlm-roberta-base/           # RxR tokenizer & config (optional)
└── pretrained/
    ├── model_step_100000.pt        # VLN-BERT backbone weights
    ├── ckpt.iter51000.pth          # CoMaR deployment / eval checkpoint
    ├── 3dff.pth                    # 3D feature fields (g3D-LF / deployment)
    ├── segm.pt                     # Semantic segmentation model
    ├── cwp_predictor.pth           # Cross-view waypoint predictor
    └── resnet18-f37072fd.pth       # ResNet-18 backbone for map heads (may be included)
```

For **VLN-CE simulation evaluation**, copy the corresponding evaluation checkpoints from the Google Drive folder into the checkpoint paths referenced by the ETPNav / g3D-LF config files (see each baseline's `vlnce_baselines/config/`).

##### 4.2 3D feature fields: `3dff.pth` (Hugging Face, required for deployment & g3D-LF)

`3dff.pth` is **not** included in the CoMaR Google Drive `Deployment/pretrained/` folder. Download it from the official g3D-LF dataset:

```bash
pip install -U "huggingface_hub[cli]"

huggingface-cli download MrZihanWang/g3D-LF 3dff.pth \
  --local-dir "$MODEL_ROOT/pretrained" \
  --local-dir-use-symlinks False
```

Alternative with `wget`:

```bash
wget -c -O "$MODEL_ROOT/pretrained/3dff.pth" \
  "https://huggingface.co/datasets/MrZihanWang/g3D-LF/resolve/main/3dff.pth"
```

##### 4.3 CLIP ViT-L/14@336px (OpenAI, required for deployment & g3D-LF)

Not included in the Google Drive bundle. Download the official OpenAI CLIP weights:

```bash
wget -c -O "$MODEL_ROOT/pretrained/ViT-L-14-336px.pt" \
  "https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt"
```

Alternative with `curl`:

```bash
curl -L -C - -o "$MODEL_ROOT/pretrained/ViT-L-14-336px.pt" \
  "https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt"
```

##### 4.4 ResNet-18 ImageNet weights (PyTorch, if missing)

If `resnet18-f37072fd.pth` is not present under `$MODEL_ROOT/pretrained/`, fetch it from the official PyTorch model zoo:

```bash
wget -c -O "$MODEL_ROOT/pretrained/resnet18-f37072fd.pth" \
  "https://download.pytorch.org/models/resnet18-f37072fd.pth"
```

##### 4.5 Deployment server file checklist

The real-world server (`Deployment/server/run.py`) expects the following files (configured in `Deployment/server/config.yaml`):

| Config key | File | Source |
|------------|------|--------|
| `bert_config` | `bert_config/bert-base-uncased/` | Google Drive → `Deployment/bert_config/` |
| `bert_config_rxr` | `bert_config/xlm-roberta-base/` | Google Drive → `Deployment/bert_config/` (RxR only) |
| `clip` | `pretrained/ViT-L-14-336px.pt` | OpenAI (Section 4.3) |
| `feature_fields_3dff` | `pretrained/3dff.pth` | Hugging Face g3D-LF (Section 4.2) |
| `segm` | `pretrained/segm.pt` | Google Drive → `Deployment/pretrained/` |
| `cwp_predictor` | `pretrained/cwp_predictor.pth` | Google Drive → `Deployment/pretrained/` |
| `resnet18` | `pretrained/resnet18-f37072fd.pth` | Google Drive or PyTorch (Section 4.4) |
| `model_weights` | `pretrained/model_step_100000.pt` | Google Drive → `Deployment/pretrained/` |
| `ckpt` | `pretrained/ckpt.iter51000.pth` | Google Drive → `Deployment/pretrained/` |

Point `Deployment/server/config.yaml` to your local paths, for example:

```yaml
paths:
  bert_config: /path/to/deployment/bert_config/bert-base-uncased
  clip: /path/to/deployment/pretrained/ViT-L-14-336px.pt
  feature_fields_3dff: /path/to/deployment/pretrained/3dff.pth
  # ... (see config.yaml for the full list)
```


## Evaluation

We have adapted the CoMaR framework for the baseline methods [ETPNav](https://github.com/MarSaKi/ETPNav) and [g3D-LF](https://github.com/MrZihan/g3D-LF). The specific implementations are included in the new `vlnce_baselines` folder provided in this repository. To evaluate the models, simply replace the original `vlnce_baselines` folder in the respective baseline repositories with the one we provide. The overall evaluation process follows the original guidelines from ETPNav and g3D-LF.Specifically, you can run the following commands for evaluation:

### For ETPNav

```bash
# Evaluate on R2R-CE
CUDA_VISIBLE_DEVICES=0,1 bash run_r2r/main.bash eval 2333

# Evaluate on RxR-CE
CUDA_VISIBLE_DEVICES=0,1,2,3 bash run_rxr/main.bash eval 2333
```

### For g3D-LF

```bash
# Evaluate on R2R-CE
bash run_r2r/main.bash eval 2347

# Evaluate on RxR-CE
bash run_rxr/main.bash eval 2347
```

## (Optional) Run on a Unitree Go2 Robot for Real-world VLN

We also validate CoMaR on a real Unitree Go2 robot equipped with an external computing dock. In our deployment setting, the VLN planning module runs on a remote server, while the low-level control modules, including path following, run onboard the robot.

Please make sure that the robot and the remote server are connected to the same local area network (LAN).

### Server Setup

Download all required models first (see **Section 4. Download Models** above), then point `Deployment/server/config.yaml` to your local `MODEL_ROOT`.

Run the server-side code:

```bash
cd Deployment/server
python3 run.py
# or use a custom config file:
python3 run.py --config /path/to/config.yaml
```

### Robot Setup

The Robot directory contains two ROS2 packages:

* robot_code: communicates with the remote server to obtain real-time subgoals and sends them to the path-following module.
* path_following: converts the received subgoals into low-level execution commands for the Unitree Go2 robot.

Create a ROS2 workspace on the robot, copy the two packages into the workspace, and build them.

Configure network and ROS topics in `Deployment/robot/config.yaml`:

```yaml
server:
  server_ip: "10.18.13.34"   # IP of the machine running Deployment/server/run.py
  port: 5000
  process_path: "/process"

robot:
  robot_ip: "10.18.33.141"   # optional, this robot's LAN IP
```

Then launch the robot-side modules:

```bash
source install/setup.bash
ros2 run robot_code robot_node -- --config /path/to/Deployment/robot/config.yaml
ros2 launch path_following path_following.launch.py
```

You can also set `COMAR_ROBOT_CONFIG=/path/to/config.yaml` instead of passing `--config`.

## Acknowledgements
Our code is based on [g3D-LF](https://github.com/MrZihan/g3D-LF), [PRET](https://github.com/iSEE-Laboratory/VLN-PRET) and [ETPNav](https://github.com/MarSaKi/ETPNav). Thanks for their great works!