# STRATA：尺度自适应组织表征聚合

Scale-aware Tissue Representation Aggregation，面向patch八分类的实验性跨层融合结构。分类是首要验证目标，同时使用现有原始/Macenko/HED协议观察染色偏移表现；没有保证分类或鲁棒性提升，更不能承诺提高3个百分点。

## 设计动机与结构

此前 MORPH/PRISM 只处理最终特征图，单次实验总体收益小、消融不一致，因此改为检验“中层纹理与高层语义互补”假设。仅凭错分表不能证明纹理丢失是根因。

EfficientNet-B0对224输入的 features[3]/[5]/[8] 输出分别为40×28×28、112×14×14、1280×7×7。各层经1×1投影到128通道、GroupNorm/GELU，空间对齐到14×14（高分辨率平均池化，低分辨率双线性插值）。

- 跨层对齐：保留相对更高分辨率的中层信息。借鉴 FPN（CVPR 2017）的侧向投影思想；此处不是完整自顶向下FPN，插值也不会恢复丢失的图像细节。
- 尺度选择：每层每通道的池化描述输入小MLP，按尺度softmax，学习逐通道的层级混合。借鉴 SKNet（CVPR 2019）及已有自适应多尺度融合思想；不主张这些基础算子的原创性。
- 残差分类：融合图经深度可分离卷积细化、池化、Linear映射，与原始1280维GAP表征相加，逐通道系数初始化0.1，再经原Dropout概率与新的8类Linear分类。保留原始高层通路；该系数是实验预设，非经过测试集挑选的最优值。

整体结构不将三个处理步骤直接当成三项原创贡献。方法名称用于标识组合；真正贡献需验证机制区别、效率/效果和相关研究。没有显式染色分解、患者聚合或WSI级预测，均使用CE全参数训练。GroupNorm不是染色不变性保证。

## 实验

`--enhancer strata`：自适应融合；`--enhancer strata_mean`：相同投影/细化/分类结构，三层等权融合，不含选择器。与 `--enhancer none` 比较跨层信息收益，再比较两种融合方式。它们从相同ImageNet预训练开始，各自新建实验，不能接其他结构的训练断点。

```bash
python src/stage1_train_8cls/train_wsi_baseline.py --root "datasets/HMU-CRC-Hist550K-FULL-CAP50" --model efficientnet_b0 --enhancer strata --run-name cap50_10ep --epochs 10 --batch-size 8 --lr 0.0001 --weight-decay 0.00001 --save-every-batches 100
```

续跑加 --resume。原始评估使用相同root/model/enhancer/run-name加 --evaluate-test。输出 `outputs/experiments/efficientnet_b0_strata/cap50_10ep/`；mean版本输出 efficientnet_b0_strata_mean。染色脚本从best checkpoint自动恢复结构，无需修改染色变换或加强测试强度。三个条件仍使用相同权重、样本和固定扰动种子，评估过程不更新模型。

训练/验证增强、学习率、batch、预算、权重选择均与基线保持一致。先依据验证集判断，再固定方案测试；已经多次查看的测试集不宜继续用于架构筛选，最终增加新WSI/外部数据确认。若要同时声称染色鲁棒性，必须对比同协议的基线扰动结果及性能下降，不能由原始分类提升直接推断。先验证结构，再单独研究训练期染色增强/一致性，并给基线相同增强对照。

新版本不包含训练期染色增强或一致性损失；同时提升是待检验目标。显存与时间需真实GPU测量。多随机种子验证尚需扩展当前固定seed42的训练器。现有训练数据/权重/报告未删除。
