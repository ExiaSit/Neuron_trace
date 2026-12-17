# Neuron_trace v0.84

本分支把原 **0.84c** 定为 **v0.84**。一次重建一张脑片中登记的目标神经元。输入包括原始裁块、同一脑片的整片光学数据和胞体登记表。输出是逐棵 SWC、坐标映射、处理记录和严格大于 20 µm 的发布子集。

## 重建流程

1. 从 V3DPBD 或 V3DRAW 读取原始裁块，在约 1 µm 网格生成图像和胞体裁块。Dataset206 分割胞体，Dataset169 分割神经突，合并后按 07 的多尺度、多方向证据修补断裂并限制表面生长。保持原前景，关闭额外胞体体积补全。
2. 用登记位置估计裁块原点，在整片 8 位原图上做跨深度配准。必要时用原生 PBD 核对像素和重采样变换。未通过的配准写入排除记录。目标 APP2 走修复后前景骨架与分割胞体，指定胞体裁块异常时可回退到修复后前景。邻域 APP2 用通过空间核对的相邻初始前景并集。两者都不直接在灰度原图上追踪。
3. 把目标 APP2 投影到同一 2 µm 网格，给每个位置生成最多 12 个胞体候选。对每个候选提取 36 维几何、路径连续性和方向特征。两套固定打分器取平均 logits 后归一化。用原 APP2 父子边解码出与目标胞体相连的子树，并检查进入其他胞体的路径。
4. 只允许目标自身和邻域 APP2 提供补枝候选。整片 16 位信号经过局部读取和池化，**Dataset180** 在这里计算光学前景证据，供补枝和末端复核使用。随后修正胞体内部拓扑、检查切片表面及侧视图、复核末端分叉。
5. 按实际体素标定用 pylib 以 1 µm 目标步长重采样，保留根、分叉和末端，对弯曲段增加必要锚点。以重采样后的物理总长度筛选发布子集。

正式入口不依赖旧版 SWC、G-Cut 或 Gemma。仓库中的旧实验工具、历史说明和 web_console 仅供旧流程维护。请使用下面的命令复现 v0.84。

## 环境和模型

实测环境为 Linux x86-64、Python 3.9、PyTorch 2.8 和 CUDA。建议使用独立环境，先安装和驱动匹配的 torch 与 torchvision。需要系统命令 Xvfb、xvfb-run、xauth 以及 Vaa3D 的 vn2 插件。

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps nnunetv2==2.5.2
export V084_PYTHON="$(command -v python)"
cp config.example.json config.local.json
```

nnUNet 的发行包声明 dynamic-network-architectures 小于 0.4，复现实验环境实际用 0.4.4。依赖已单列在 requirements.txt，第二步保留该组合。pip check 仍会报告这项版本差异。旧 G-Cut 测试额外依赖 OR-Tools，部分 GPU 测试依赖 CuPy。正式入口不要求安装这两个包。

- 权重单独提供。将受信任的模型包解到本地，使配置的 models 目录直接包含 [校验清单](models.sha256.json) 中的相对路径。包括三个分割网络的 fold 0 权重及各自两份描述文件、两个几何打分器和两个末端模型。程序在加载前核对 SHA-256。不要从不可信来源加载 PyTorch 或 joblib 文件。
- app2_neighbor 指向实际的 Vaa3D 可执行程序，必须返回 cnn_type=2。app2_target 必须返回 cnn_type=3。程序会检查 APP2 日志。模板中的 tools/vaa3d-cnn3 复现特定 Vaa3D 3.601 Linux 插件的设置，依赖 GDB 和允许调试自己启动的子进程的环境。它先核对插件哈希，只对当前调用设置参数，不写入插件文件。其他插件请提供原生支持该参数的目标追踪启动器，该启动器须兼容 Vaa3D 命令行。
- 所有数据与模型路径在本地配置。相对路径相对于配置文件，单独的命令名从 PATH 查找。配置中的 nnunet 和 V084_PYTHON 应属于同一环境。默认 4 个工作进程，内存有限时先降到 1。每个脑片使用单独的新输出目录。

## 准备数据

[配置模板](config.example.json) 中 document_name 选定一张脑片，crops 指向该片的原始细胞裁块根目录。用 UTF-8 CSV 填写 metadata。以下为虚构示例。

```csv
cell_id,document_name,v3dpbd_file,original_x,original_y,original_z,soma_x,soma_y,soma_z,xy_resolution,z_resolution
1,EXAMPLE,1.v3dpbd,680,490,45,180,190,45,280,1000
2,EXAMPLE,2.v3dpbd,730,540,45,180,190,45,280,1000
```

- 每个数字 ID 在本片内唯一。建议保留该片全部有效细胞，缩小输入名单会改变竞争和补枝。v3dpbd_file 是裁块根目录下的相对路径，支持小端 8 位 .v3dpbd 和 .v3draw。仅凭整片与胞体点不能恢复原裁块的精确范围。
- original_x/y/z 为原生整片体素坐标，soma_x/y/z 为同一胞体在原始裁块内的体素坐标，均从 0 起算。xy_resolution 和 z_resolution 是 nm/体素。数组轴序为 ZYX。
- image_8bit 是同一成像坐标系下的小端 8 位整片 V3DRAW。optical_16bit 是同尺寸原生 16 位 V3DRAW 或项目分块 H5。H5 按通道、分辨率层、图块组织，levelRes、levelMinPt、levelMaxPt 使用 XYZ。要求原生层无压缩，每个 chunk 覆盖图块的一张 Z 平面。支持 uint16 单通道和打包通道。普通三维 HDF5 数组请先转成对应 V3DRAW。

## 运行与核对

```bash
./run.sh 0.84 check --config config.local.json
./run.sh 0.84 reconstruct --config config.local.json
```

0.84c 和 v0.84 是同一入口的别名。check 检查数据头、标定、坐标、程序和模型校验值。完整配准、解码和光学核对在 reconstruct 阶段进行。同一命令可复用已完成阶段。代码、配置、元数据或输入文件的尺寸和修改时间发生变化时请用新目录。保留中间产物的相对关系与绝对路径，部分阶段使用符号链接。避免并发写入同一任务或禁用 Python 断言。

| 输出目录下的路径 | 内容 |
| --- | --- |
| prepared/、inputs/ | 预处理、分割、修复及逐步日志 |
| registered/input/registration.json、excluded.json | 配准证据和未通过目标 |
| registered/neighbor/availability.json | 邻域候选是否可用及缺失原因 |
| reconstruction/trace_status.json | 目标追踪纳入与排除情况 |
| reconstruction/production/output/pre_resample/swc/ | 重采样前的最终形态 |
| reconstruction/production/output/final/swc/、audit.json | 重采样后的全部 SWC 与逐棵长度、节点和哈希 |
| reconstruction/metadata.csv | 成功导出的全部记录及坐标映射 |
| reconstruction/publish_20um_swc/、metadata_1um.csv | 严格大于 20 µm 的文件与配套记录 |

SWC 的 XYZ 仍为重采样裁块局部坐标。计算长度时，逐轴乘以 metadata 中的 um_per_swc。转换到整片时，逐轴使用 `native = (swc + 0.5) * scale + offset - 0.5`，再乘 native_pitch 得到 µm。soma_native 是由登记种子经配准映射得到的位置。不要把 1 µm 采样间隔当成全局坐标单位。

## 重训归属打分器

```bash
cp train.example.json train.local.json
# 将示例替换成自己的训练与验证图、人工标注和保留测试 ID
./run.sh 0.84 train --config train.local.json
```

[训练模板](train.example.json) 中每个 section 指向已生成 graph 和 model 的 reconstruction 目录。按空间拆分后分别生成训练区和验证区的图，防止两个区域共享同一批候选。每个 references 项提供目标 ID、已配准到整片物理坐标的人工 SWC（manual_um）和可选的有效范围 bbox_um。请预先排除未核验片段。不同分组的 ID 必须互斥。测试 ID 只做排除检查。

沿人工边以不超过 0.75 µm 的间隔采中点。网格位置到最近人工中心线距离至多 2 µm，并且次近距离比最近距离多出 0.75 µm 以上时，给出归属标签。真实归属缺席候选的行标为 -1，训练跳过这些行，验证计入分母。也可把单个 section 项替换为 `{"bank":"./data/prepared-bank"}`，目录内为 fit_features.npy（N×12×36）、labels.npz（owner、mask、y）。

两次训练种子为 250115、250116。按各细胞有效位置数的倒数加权抽样，每步 384 行，AdamW 训练 1800 步，学习率从 0.0008 余弦下降到 0.0001，每 200 步验证，保存最佳权重。输出到全新目录的 geometry/ 和 training.json。重训只覆盖归属打分器，默认推理仍锁定正式权重。

正式版训练使用主片训练区 53 棵和外片 210 棵人工参考，262 棵有有效训练行，合计 428,877 行。验证集 18 棵、36,167 行。原标签、划分和特征缓存不随仓库发布。用自己的标注训练会得到不同模型。

## 检查发布内容

```bash
python -m unittest discover -s tests -p 'test_release.py'
python tools/check_public_tree.py
```

第二条命令检查 Git 暂存区的全部文件，包括未改动的文件。仅提交模板和校验值。本地配置使用 *.local.json，原图、权重、登记表、SWC 及运行日志留在仓库外或忽略目录中。
