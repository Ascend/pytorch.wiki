# 在昇腾上原生使用PyTorch

## 1.实验介绍

昇腾是首个登陆 PyTorch 官网、接入官方下载入口的中国硬件，TorchNPU 分支仓上架于 [https://pytorch.org/get-started/additional-platforms/](https://pytorch.org/get-started/additional-platforms/)，开发者可直接在 PyTorch 官网获取昇腾适配安装包，大幅降低环境部署门槛。另外也是首个纳入社区官方HUD测试结果的中国硬件以及全量特性原生支持的中国硬件。
实验将依次体验三大核心能力：一是一键下载安装 Ascend for PyTorch，快速完成环境就绪；二是 TorchInductor 图模式能力，感受编译优化带来的推理加速；三是分布式训练能力，验证多卡并行作业的调度与执行。
通过实操，开发者能够直观感受到昇腾对 PyTorch 主流能力的全面适配，理解昇腾算力与全球主流 AI 框架社区协同共建的成果，为后续大模型训练、推理迁移打下基础。

## 2.实验内容

### 2.1 图模式

**切换 conda 环境**

```bash
conda activate graph
```

**安装 torch_npu 以及相关依（已安装，可跳过）**

```bash
# 安装PyTorch及TorchNPU
pip3 install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu && pip3 install torch-npu==2.9.0.post6

# 安装依赖
pip3 install attrs cython numpy decorator sympy cffi pyyaml pathlib2 psutil protobuf scipy requests absl-py --user

# 安装triton-ascend
pip install triton-ascend==3.2.1 --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi
```

**验证TorchNPU**

```bash
python3 -c "import torch;import torch_npu; a = torch.randn(3, 4).npu(); print(a + a);"
```

**结果参考**

```bash
tensor([[-0.6266,  2.1316, -0.2196, -1.7170],
        [-1.6232,  0.4294, -3.7008,  0.4863],
        [ 2.0245, -3.6299,  2.4788,  0.1771]], device='npu:0')
```

#### 2.1.1 Dynamo

**执行命令**

```bash
python '/workspace/samples/graph/Dynamo.py'
```

**执行结果**

```bash
===== 第 1 次构图/重编译 =====
graph():
    %l_x_ : torch.Tensor [num_users=2] = placeholder[target=L_x_]
    %sin : [num_users=1] = call_method[target=sin](args = (%l_x_,), kwargs = {})
    %cos : [num_users=1] = call_method[target=cos](args = (%l_x_,), kwargs = {})
    %add : [num_users=1] = call_function[target=operator.add](args = (%sin, %cos), kwargs = {})
    %relu : [num_users=1] = call_function[target=torch.relu](args = (%add,), kwargs = {})
    return (relu,)

===== 第 2 次构图/重编译 =====
graph():
    %s77 : torch.SymInt [num_users=0] = placeholder[target=s77]
    %l_x_ : torch.Tensor [num_users=2] = placeholder[target=L_x_]
    %sin : [num_users=1] = call_method[target=sin](args = (%l_x_,), kwargs = {})
    %cos : [num_users=1] = call_method[target=cos](args = (%l_x_,), kwargs = {})
    %add : [num_users=1] = call_function[target=operator.add](args = (%sin, %cos), kwargs = {})
    %relu : [num_users=1] = call_function[target=torch.relu](args = (%add,), kwargs = {})
    return (relu,)
compile times = 2
```

#### 2.1.2 编译后端：Inductor- Triton

**执行命令**

```bash
python '/workspace/samples/graph/Inductor_Triton.py'
```

**参考结果**

```bash
eager 0.500 ms | compiled 0.202 ms | speedup 2.48x
```

### 2.2 分布式

**切换 conda 环境**

```bash
conda activate parallel
```

**安装 torch_npu 以及相关依（已安装，可跳过）**

```bash
# 安装PyTorch及TorchNPU
pip3 install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu && pip3 install torch-npu==2.10.0

# 安装依赖
pip3 install attrs cython numpy decorator sympy cffi pyyaml pathlib2 psutil protobuf scipy requests absl-py --user

# 安装triton
pip install triton
```

**验证TorchNPU**

```bash
python3 -c "import torch;import torch_npu; a = torch.randn(3, 4).npu(); print(a + a);"
```

**结果参考**

```bash
tensor([[-0.6266,  2.1316, -0.2196, -1.7170],
        [-1.6232,  0.4294, -3.7008,  0.4863],
        [ 2.0245, -3.6299,  2.4788,  0.1771]], device='npu:0')
```

**安装TorchTitan项目依赖（已安装，可跳过）**

```bash
cd /workspace/samples/FSDP2/torchtitan && pip install -r requirements.txt
```

**安装modelscope（已安装，可跳过）**

```bash
pip install modelscope
```

**下载Qwen/Qwen3-0.6B模型（已安装，可跳过）**

```bash
mkdir -p /workspace/samples/FSDP2/torchtitan/assets/hf/Qwen3-0.6B
cd /workspace/samples/FSDP2/torchtitan/assets/hf/Qwen3-0.6B
modelscope download --model Qwen/Qwen3-0.6B --local_dir .
```

**启动训练任务**

```bash
cd /workspace/samples/FSDP2/torchtitan/ && NGPU=2 CONFIG_FILE="./torchtitan/models/qwen3/train_configs/qwen3_0.6b.toml" bash ./run_train.sh
```

**当界面出现以下信息时，训练已经成功拉起**

```bash
[rank0]:[titan] 2026-09-14 03:37:40,673 - root - INFO - step:  1  loss: 12.3996  grad_norm: 10.3153  memory:  6.29GiB(10.27%)  tps: 1,347  tflops: 1.83  mfu: 0.59%
[rank0]:[titan] 2026-09-14 03:37:40,674 - root - INFO - Synchronizing and adjusting timeout for all ProcessGroups to 0:01:40
[rank0]:[titan] 2026-09-14 03:37:40,795 - root - INFO - step:  2  loss: 11.3714  grad_norm:  9.6958  memory:  7.12GiB(11.61%)  tps: 16,922  tflops: 23.04  mfu: 7.38%
[rank0]:[titan] 2026-09-14 03:37:40,906 - root - INFO - step:  3  loss: 11.4575  grad_norm: 34.6050  memory:  7.12GiB(11.61%)  tps: 18,473  tflops: 25.15  mfu: 8.06%
[rank0]:[titan] 2026-09-14 03:37:41,021 - root - INFO - step:  4  loss: 11.4183  grad_norm:  5.6446  memory:  7.12GiB(11.61%)  tps: 17,809  tflops: 24.24  mfu: 7.77%
[rank0]:[titan] 2026-09-14 03:37:41,140 - root - INFO - step:  5  loss: 10.5926  grad_norm:  3.2427  memory:  7.12GiB(11.61%)  tps: 17,348  tflops: 23.62  mfu: 7.57%
[rank0]:[titan] 2026-09-14 03:37:41,255 - root - INFO - step:  6  loss: 10.2075  grad_norm:  2.6949  memory:  7.12GiB(11.61%)  tps: 17,842  tflops: 24.29  mfu: 7.79%
[rank0]:[titan] 2026-09-14 03:37:41,379 - root - INFO - step:  7  loss: 10.1101  grad_norm:  2.3120  memory:  7.12GiB(11.61%)  tps: 16,595  tflops: 22.59  mfu: 7.24%
[rank0]:[titan] 2026-09-14 03:37:41,478 - root - INFO - step:  8  loss:  9.7156  grad_norm:  2.1077  memory:  7.12GiB(11.61%)  tps: 20,623  tflops: 28.08  mfu: 9.00%
[rank0]:[titan] 2026-09-14 03:37:41,578 - root - INFO - step:  9  loss:  9.5506  grad_norm:  2.1022  memory:  7.12GiB(11.61%)  tps: 20,560  tflops: 27.99  mfu: 8.97%
[rank0]:[titan] 2026-09-14 03:37:41,685 - root - INFO - step: 10  loss:  9.4354  grad_norm:  2.8471  memory:  7.12GiB(11.61%)  tps: 19,190  tflops: 26.12  mfu: 8.37%
[rank0]:[titan] 2026-09-14 03:37:41,686 - root - INFO - Sleeping 2 seconds for other ranks to complete
[rank0]:[titan] 2026-09-14 03:37:43,686 - root - INFO - Training completed
[rank0]:[titan] 2026-09-14 03:37:43,916 - root - INFO - Process group destroyed
```
