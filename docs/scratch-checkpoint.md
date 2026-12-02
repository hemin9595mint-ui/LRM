# 水下五帧增强 · 从零训练

生成器和 PatchGAN 判别器在第 1 轮现场初始化。原有服务器可沿用现有 Python 环境和数据。新环境使用 Python 3.10 或更高版本、PyTorch 2.1 或更高版本、NumPy 和 Pillow。

## 训练

仓库保留生成 `runs/scratch/generator.pt` 的历史训练和推理实现。仓库根目录的 `train.py` 用于训练 UVE。单独重跑旧架构时，在仓库根目录执行：

```bash
python -m training.scratch --epochs 200 --output runs/new_scratch --device cuda
```

默认把五帧序列放在 `LRM/sequences/`，独立照片放在 `LRM/inputs/`。已有服务器上的原目录名也能识别。新训练权重写入 `runs/new_scratch/`。

使用其他数据根目录时，加 `--bundle-root /path/to/data-root`，并在该路径下保留 `LRM/` 的层级；也可用 `--train`、`--val`、`--target` 分别指定清单和目标图片路径。默认每批 2 个样本、训练裁剪 192×192、学习率 0.0002、随机种子 42。需要开展另一组从零实验时，用 `--output runs/scratch_second` 指定新目录，可同时指定新的 `--seed`。

## 训练信号

生成器用 Retinex 分离光照和反射率，直接将光照代入水下成像公式的 A。四个 Mamba 模块参与五帧特征融合，生成器自身的 RGB 输出头给出最终图像。

训练在 IWUV 连续五帧和 raw-890 独立单图之间轮换。对实际输入施加一组额外的通道衰减、散射和轻度模糊，以加入这些退化前的观测图作为相对恢复目标。真实五帧共用退化参数，并约束重建、边缘和低运动区域的时间一致性。训练还利用整幅图像的通道统计提供较弱的颜色约束。raw-890 本身是水下照片；在真实序列批次，它作为 PatchGAN 独立取样的目标域，序列与单图之间没有逐像素配对。训练和验证误差衡量这些自监督目标，实际清晰度与颜色应结合输出图判断。

## 测试

验证选出的生成器保存在本次训练输出目录的 `generator.pt`。仓库随附的第 141 轮权重位于 `runs/scratch/generator.pt`。对自定义 `test/` 下的独立照片按原尺寸处理：

```bash
python infer.py --mode single --checkpoint runs/scratch/generator.pt --input test --output results/test_scratch --device cuda
```

对 IWUV 测试集进行真实五帧推理：

```bash
python infer.py --mode sequence --checkpoint runs/scratch/generator.pt --input LRM/IWUV/test --output results/iwuv_scratch --device cuda
```

推理直接保存生成器输出的 RGB 图像。单图模式适合混合尺寸的照片，序列模式按各个视频子目录处理连续帧。输出目录应为新目录或空目录。

## 继续自己的实验

`last.pt` 保存本次训练的模型、判别器、优化器及历史记录。若需恢复自己刚才的训练，指定对应运行的完整权重文件和目标总轮数：

```bash
python -m training.scratch --resume runs/new_scratch/last.pt --epochs 200 --device cuda
```
