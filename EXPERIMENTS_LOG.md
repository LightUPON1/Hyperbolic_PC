# Hyperbolic_PC 实验记录与避坑指南 (EXPERIMENTS_LOG.md)

> **对应论文**：*Hyperbolic Contrastive Learning for Hierarchical 3D Point Cloud Embedding* (`arXiv:2501.02285v2`)  
> **代码仓库**：`/DataDisk2/zzy/CodeSpace/Hyperbolic_PC`（本机 Mutagen 同步路径 `/Users/lightupon/ServerCodeSpace/Hyperbolic_PC`，GitHub `origin/main`）  
> **运行环境**：远程 `4090` 服务器（4× RTX 4090 24 GB），Conda `/DataDisk2/zzy/envs/torch1_raw`（Python 3.7.16, PyTorch 1.13.1+cu117）  
> **硬件约束**：全程仅使用 **GPU 0 与 GPU 1**，绝不占用 GPU 2 / GPU 3；所有远端训练任务均在 `tmux` 会话 `hyp_centroid_fix` 中后台运行（支持本机休眠）。  
> **最后更新**：2026-12-01 11:40 (CST)

---

## 一、核心问题审计与代码修复清单

### 1.1 原论文公式 5 与原代码缺陷（全部实测复现）
1. **论文公式 5（第 4 页）两处数学错误**：
   - 测地半径写成 $\sqrt{1/c}\cosh^{-1}(\sqrt{1/c+\|\mathbf{p}_{\text{space}}\|^2})$，漏乘曲率 $c$（正确应为 $\sqrt{1/c}\cosh^{-1}(\sqrt{1+c\|\mathbf{p}_{\text{space}}\|^2}) = \frac{1}{\sqrt{c}}\operatorname{asinh}(\sqrt{c}\|\mathbf{p}_{\text{space}}\|)$）。
   - 目标损失写成向量减标量广播 $\|\mathbf{Z}_e - p\|^2$，而非质心测地半径标量差 $(d_{\mathcal{L}}(\mathbf{O},\mathbf{Z}_e)-p)^2$。
2. **原代码 `ReCon_meru.py` 目标尺度错 15× + 常数底噪 `705.37`**：
   - 原版按 `acosh(s / _curv) / sqrt(_curv)`、`s=[1.0, 1.2, 2.0]` 计算目标；在冻结 MERU 曲率 $c=0.100000$ 下算出 `[9.465, 10.044, 11.663]`（比真实 MERU 半径 `0.53–0.78` 大 15 倍），广播范数产生常数底噪 $\sqrt{512}(r+q+p)=705.37$（与作者日志 `experiments/rerange/key_record_12345_20240911_162621.log` 中 `Losses = 707.7` 完全吻合）。
3. **原代码 `models/lorentz.py:refined_einstein_midpoint` 4 处级联 Bug**：
   - `x.T` 后再按 `dim=-1` 求范数，把特征维 `D=512` 错算成了 batch 维 `B`；
   - Lorentz 因子形状 `(512, 1)` 在分子分母中完全约掉，退化为未归一化的 batch 求和；
   - `klein2hyperboloid` 在 `(512, 1)` 上做了逐元素平方；
   - `hyperboloid2klein` 遗漏 $\sqrt{c}$ 因子。
4. **原代码其他影响评测/训练的 Bug**：
   - `models/lorentz.py:lorentz_distance_matrix` 误调 Poincaré 距离而非真实 Lorentz 测地距离；
   - `models/ReCon_meru.py` 默认 `--entail_weight 0.1` 比作者成功日志使用的 `0.001` 大 100 倍，会导致 `MAE_encoder` 直接塌缩；
   - `models/ReCon_meru.py` 多实例共享全局 `MERU_pretrained_model` 的标量参数存储，同一进程加载多个 checkpoint 会互相覆盖。

### 1.2 已提交 GitHub (`origin/main`) 的修复与新增脚本
| Commit | 内容摘要 |
|---|---|
| `20738d9` | 在 `models/lorentz.py` 新增 float64 规约的精确 `lorentz_centroid` 与平滑 `dist_to_origin`；在 `ReCon_meru.py` / `parser.py` / `runner_pretrain.py` 新增 `--centroid_mode {legacy,fixed,adaptive,mean_radius}`、`--centroid_mid_ratio`、`--fast_teacher`、`--amp`、`--validate`、`--max_epoch` 与分项 loss 日志；新增 `tools/test_centroid_fix.py`。 |
| `dd234de` | 升级 `verify_hierarchy.py`（Table I、Fig. 1c/2b、Fig. 2a whole→part、真实质心半径、`cos_pts`、5 项蕴含锥率）；新增 `tools/train_sae_analysis.py`（Section V-B / Fig. 3 稀疏字典解耦）；泛化 `log_read.py`；`main.py` 支持 `--zeroshot_meru`；修复 `lorentz_distance_matrix`；优化 `LinearSVC(dual=False)`（快 ~200×）、`skip_frozen_teacher=True`（ckpt `1.2 GB → 586 MB`）及 `NO_SAVE_CKPT`。 |
| `b86456f` | 将默认 `--entail_weight` 从 `0.1` 对齐为 `0.001`（匹配作者成功日志，避免编码器塌缩）。 |
| `a76e70b` | `tools/builder.py` / `tools/runner_pretrain.py` 关闭非训练集及验证集 DataLoader 的 `persistent_workers`（常驻 worker 从 96 降至 32）。 |
| `4eb6951` | `verify_hierarchy.py` 克隆多 MERU 共享标量参数防污染；`tools/runner_finetune.py` 将 `ckpt-last` 改为每 10 epoch 及末轮保存（`ckpt-best` 仍每次刷新即存）。 |

> **未提交的本机路径配置**（仅留在 `4090` 工作区）：`cfgs/dataset_configs/ShapeNet-55.yaml` 已指向空闲盘 `/DataDisk1/public/ShapeNet55-34/`，其余 ModelNet / segmentation / meru 路径指向 `/DataDisk2/zzy/...`。

---

## 二、Stage 0：教师标定与性能基准

日志：`experiments/centroid_fix_logs/stage0_calibrate.log`

1. **冻结 MERU 教师几何标定**（ShapeNet-55，80×128）：
   - 冻结曲率与尺度：$c = 0.100000$，`visual_alpha = 0.326946`，`textual_alpha = 0.246436`，`pts_alpha = 0.044194`。
   - **Text 教师 (`txt_feat`)**：Lorentz 质心半径 `0.4541 ± 0.0039`，样本均值半径 `0.5813 ± 0.0027`，平均两两余弦 `0.6108`。
   - **Image 教师 (`img_feat`)**：Lorentz 质心半径 `0.7733 ± 0.0011`，样本均值半径 `0.7820 ± 0.0007`，平均两两余弦 `0.9784`。
   - **自然中点**：质心模式 `0.614`（`[0.454, 0.614, 0.773]`），样本均值模式 `0.682`（`[0.581, 0.682, 0.782]`）。
2. **原版 `meru_withHyploss2/` 全部 4 个作者遗留权重实测核验**：

| 权重文件 | Epoch | 保存 `best_acc` | `txt_tok` | `pts` (whole) | `pts_part` | `img_tok` | `cos_pts` | `Cone(t⊐p)` / `Cone(p⊐i_tok)` / `Cone(p⊐i_feat)` / `Cone(p⊐part)` |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `ckpt-last1.pth` | 7 | `92.99%` | `0.575` | `0.615` | `0.268` | `0.451` | `0.99954` | `0% / 0% / 0% / 0%` |
| `ckpt-last.pth` | 25 | `92.99%` | `0.602` | `0.935` | `0.520` | `0.666` | `0.99950` | `0% / 0% / 0% / 0%` |
| `ckpt-last-137.pth` | 137 | `92.99%` | `0.621` | `0.687` | `0.656` | `0.686` | `0.99945` | `0% / 0% / 0% / 2.3%` |
| `ckpt-last-153.pth` | 153 | `93.03%` | `0.622` | `0.685` | `0.657` | `0.685` | `0.99960` | `0% / 0% / 0% / 0.6%` |

   - **关键结论**：所有 4 个遗留权重中，512 维双曲输出 `pts` 均严重方向塌缩（`cos_pts ≈ 0.9995–0.9996`）、学生 `img_tok` 均缩在 `pts` 以内、`pts_part < pts_whole` 倒挂、蕴含锥几乎全为 `0%`；之所以 384 维 SVM 仍有 `93.03%`，是因为优化器将错误梯度吸收在 `pts_proj` 线性层中，底层 `MAE_encoder` 仍由 `mdm + csc + part_forward` 维持健康。
3. **提速基准测试**（RTX 4090，PyTorch 1.13.1）：
   - 纯 FP32：`0.633 s/batch`
   - `--fast_teacher`（冻结教师 `no_grad + FP16`，`exp_map0` 保持 FP32，最大误差 `1.2e-4`）：**`0.517 s/batch`（+18.3%）**
   - `--amp`（BF16 autocast）：**`2.544 s/batch`（慢 5×，禁用！）**

---

## 三、Stage 1：预训练实验记录

| 实验名 (`exp_name`) | 关键配置 | 训练进度 | ModelNet40 SVM 轨迹 | 结果与结论 |
|---|---|---|---|---|
| `ablation_entail_only` | `entail_weight=0.1`, 无 centroid | Ep 14 停止 | Ep 14 掉至 `4.0519%` | ❌ **塌缩**：`entail_weight=0.1` 比 `mdm≈0.0035` 大 ~30×，压垮 `MAE_encoder`（`std≈1e-6`）。 |
| `centroid_fixed_w01` | `entail_weight=0.1`, `fixed`, `cw=0.1` | Ep 24 停止 | Ep 24 掉至 `4.0519%` | ❌ **塌缩**：同上，`entail_weight=0.1` 过大。 |
| `centroid_fixed_ew001_cw001` | `entail_weight=0.001`, `fixed [0.454,0.614,0.773]`, `cw=0.01` | Ep 30 停止 | Ep 25 峰值 `90.11%` → Ep 29–30 掉至 `4.0519%` | ❌ **塌缩**：跨 55 类的全局 Einstein 质心半径在 `cw=0.01`（仍高于 `mdm`）下过度挤压方向分布。 |
| `centroid_fixed_ew001_cw0001` | `entail_weight=0.001`, `fixed [0.454,0.614,0.773]`, `cw=0.001` | Ep 83 手动停止 | Ep 0 `81.52%` → Ep 15 `88.45%` → Ep 30 `90.44%` → **Ep 55 `91.8963%`** → Ep 80 `91.53%` | ✅ **稳定无塌缩**：降权 10× 顺利通过 Ep 25–40；保留 Ep 55 `ckpt-best.pth` 作消融对照（同阶段 SVM 比 `mean_radius` 低 ~0.5%，但对冻结教师图像锥率极高 `88.20%`）。 |
| **`centroid_meanrad_ew001_cw001`** | `entail_weight=0.001`, `mean_radius (mid=0.5)`, `cw=0.01` | Ep 288 手动停止（归档 `ckpt-epoch-285.pth`） | Ep 0 `81.60%` → Ep 70 `92.3825%` → Ep 185 `92.42%` → Ep 240 `92.71%` → **Ep 275 `92.7877%`** (`ckpt-best.pth`) → Ep 285 `92.4230%` | ✅ **主线成功**：全程稳定零塌缩，`mdm` 收敛至 `0.00223`，`entail=0.00000`，`cent=0.00000`，SVM 达作者固定曲率参考水平（`2290/2468 = 92.7877%`）。 |

---

## 四、Stage 2：全量双曲几何与 SAE 字典解耦评估

输出目录：`experiments/stage2_ep275/`（日志 `stage2.log`，基于不可变权重 `ckpt-epoch-275.pth` 与其他 4 模型同批次对比）

### 4.1 5 模型全量 409-batch 几何层次对比（52,352 样本）

#### （1）三模态原点距离、真实质心半径与层次顺序（Fig. 1c / Fig. 2b）
| 模型 | `dist0(Text)` | `dist0(Pts)` | `dist0(Img)` | 真实质心半径 `r_txt / r_pts / r_img` | `Text < Pts < Img` |
|---|---:|---:|---:|:---:|:---:|
| `CLIP-based` (cos to `[ROOT]`) | `0.304` | `0.110` | `0.211` | — | ❌ (`Pts < Img < Text`) |
| `MERU-based` (`woHyploss`) | `0.535` | `0.157` | `0.777` | `0.455 / 0.155 / 0.774` | ❌ (`Pts` 原点坍缩) |
| `Ours-orig` (`meru_withHyploss2` ep 153) | `0.628` | `0.687` | `0.686` | `0.556 / 0.687 / 0.684` | ❌ (学生 `img_tok` 压在 `pts` 内) |
| `Ours-fixed-ep55` (`fixed, cw=0.001`) | `0.518` | `0.633` | `0.785` | **`0.453 / 0.621 / 0.783`** | ✅ 严格分离 |
| **`Ours-meanrad-ep275`** (`mean_radius`) | **`0.573`** | **`0.680`** | **`0.784`** | **`0.500 / 0.669 / 0.781`** | ✅ 严格分离 |

#### （2）Whole→Part（Fig. 2a）、方向多样性与逐样本蕴含锥满足率
| 模型 | `Pts_whole → Pts_part` | `Text_whole → Text_part` | `cos_pts` | `Cone(Txt_tok⊐Pts)` | `Cone(Pts⊐Img_tok)` | `Cone(Pts⊐Pts_part)` | `Cone(Pts⊐Img_feat)` | `Cone(Txt_feat⊐Pts)` |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| `MERU-based` | `0.157 → 0.054` ❌ | `0.535 → 0.535` | `0.97669` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` |
| `Ours-orig` | `0.687 → 0.657` ❌ | `0.628 → 0.620` | **`0.99961`** ❌ | `0.00%` | `0.00%` | `0.60%` | `0.00%` | `0.00%` |
| `Ours-fixed-ep55` | **`0.633 → 1.183`** ✅ | `0.518 → 0.509` | **`0.96035`** | `98.58%` | `100.00%` | `99.98%` | **`88.20%`** | `3.63%` |
| **`Ours-meanrad-ep275`** | **`0.680 → 0.794`** ✅ | `0.573 → 0.515` | **`0.96913`** | **`99.31%`** | **`99.92%`** | **`100.00%`** | `26.49%` | `5.30%` |

#### （3）Table I Gromov 相对双曲度 $\delta_{\text{rel}}$（越低越树状）
| 模型 | `text_token` (Hyp / Euc) | `pts` (Hyp / Euc) | `img_token` (Hyp / Euc) |
|---|:---:|:---:|:---:|
| `CLIP-based` (Euc) | `0.232` | `0.326` | `0.273` |
| `MERU-based` | `0.223 / 0.223` | `0.266 / 0.266` | `0.307 / 0.307` |
| `Ours-orig` | `0.268 / 0.268` | `0.296 / 0.293` | `0.242 / 0.242` |
| `Ours-fixed-ep55` | `0.264 / 0.264` | `0.352 / 0.352` | `0.271 / 0.271` |
| `Ours-meanrad-ep275` | `0.246 / 0.246` | `0.329 / 0.329` | `0.302 / 0.302` |

### 4.2 SAE 稀疏字典解耦对比（Fig. 3a / 3b，52,468 样本，512 → 2560 原子，50 epochs，`l1_coef=1e-2`）
特征已缓存至 `experiments/stage2_ep275/sae_{meanrad_ep275,ours_orig}/feats.pt`。

| 指标 | `Ours-orig` (`meru_withHyploss2`) | **`Ours-meanrad-ep275`**（修复版） | 对比变化 |
|---|---:|---:|---|
| `dead_atom_pct`（死原子率 ↓） | `80.55%` | **`55.66%`** | **-24.89 pp** |
| `active_atom_pct_gt_1pct`（>1% 高频原子 ↑） | `0.43%` (11 个) | **`1.29%`** (33 个) | **3.0×** |
| `l0_per_sample`（每样本激活原子数） | `4.69` | **`15.04`** | **3.2×** |
| `mean_abs_atom_cos`（原子平均余弦绝对值） | `0.0354` | `0.0354` | 均高度近似正交 |
| `recon_mse`（重构 MSE） | `1.08e-7` | `2.85e-7` | 原版更低因塌缩近 1D，仅 4.7 原子即可复原 |
| Fig. 3b 10 类激活峰纵轴上限 | `0.5%`（多数类仅 1 原子） | **`2.5%`**（5×，类间峰清晰分离） | 类别区分度显著更强 |

---

## 五、Stage 3：下游微调进度与待办（基于 `ckpt-epoch-285.pth`）

| 任务 | GPU | 配置 / 实验名 | 状态 | 当前实测结果 | 论文基线 (`Ours`) |
|---|---|---|---|---|---|
| **ModelNet40 1k** | GPU 1 | `finetune_modelnet_meru.yaml` / `meanrad_ep285_mn40_1k` | 🔄 运行中（Ep 190 / 300，剩余 ~1.8h） | 当前最佳 **`93.1929%`** (Ep 23)，近期 `92.1–92.9%` | `93.64%` |
| **ModelNet10 1k** | GPU 1 | `finetune_modelnet10.yaml` / `meanrad_ep285_mn10_1k` | ⏳ 队列中（MN40 完后自动续跑，~0.8h） | — | `95.37%` |
| **MN40 / MN10 Voting** | GPU 1 | `--test`（排在两项训练完成后自动跑，~1.5–2h） | ⏳ 队列中 | — | `93.64%` / `95.37%` |
| **ShapeNetPart 分割** | 待定 (GPU 0 空闲) | `segmentation/main.py`（~15–16h） | ⏸ 待启动 | — | `mIoU_C 84.91 / mIoU_I 86.49` |
| **ModelNet40 8k** | 待定 (GPU 0 空闲) | `finetune_modelnet_8k.yaml`（~9.5h） | ⏸ 待启动 | — | `94.30%` |
| **ModelNet40 Few-shot (40 folds)** | 待定 (GPU 0 空闲) | `fewshot.yaml`（须加 `NO_SAVE_CKPT=1`，~3.5h） | ⏸ 待启动 | — | `97.4 / 99.1 / 93.5 / 95.9` |

---

## 六、今后必看避坑清单（Pitfalls & Guardrails）

### A. 数学、损失与表示几何类
1. **警惕正则权重超过 `mdm` 触发编码器塌缩**：
   - 预训练 `mdm` 稳定在 `0.0022–0.0035`；一旦 `entail_weight=0.1` 或全局 `fixed centroid_weight=0.01`，双曲梯度会压倒点云重构，导致 `MAE_encoder` 塌缩为常数输出（ModelNet40 SVM 雷打不动卡在 **`4.0519%` = `100/2468`**，即全预测最大类）。
   - **安全经验值**：`entail_weight=0.001`；`mean_radius` 下 `centroid_weight=0.01` 稳定，全局 `fixed` 需压至 `centroid_weight=0.001`。
2. **慎开自动加权 `auto_weight=awl`**：
   - `AutomaticWeightedLoss` 形式为 $\sum_i(e^{-s_i}\mathcal{L}_i + 0.5 s_i)$，稳态解满足 $e^{s_i}=2\mathcal{L}_i$，**数值越小的损失反而获得越大权重 $e^{-s_i}$**。`entail / centroid` 比 `mdm` 小 2–3 个数量级，开启 `awl` 会将其权重放大几十至上百倍，极易诱发塌缩或低秩退化。
3. **1D 原点距离图 ≠ 双曲蕴含锥成立**：
   - Fig. 2b 只反映 1D 半径顺序 $r_{\text{txt}} < r_{\text{pts}} < r_{\text{img}}$，无法检测高维方向偏角（同心圆上 12/3/6 点钟方向半径正确但锥包含率为 `0%`）。
   - 验证层次结构必须同时报：**真实 Lorentz 质心半径**、**`cos_pts` 方向多样性**、以及**逐样本 `Cone` 满足率**，并严格区分学生投影头（`_tok`）与冻结教师（`_feat`）。
4. **小曲率下 Gromov $\delta_{\text{rel}}$ 的解释边界**：
   - 当冻结 $c=0.1$ 且 $r\approx 0.68$ 时，$\sqrt{c}\,r\approx 0.215 \ll 1$，局部空间近乎欧氏，因此 $\delta_{\text{hyp}}$ 与 $\delta_{\text{euc}}$ 几乎一致；此外 1D 方向塌缩（如原版 `cos_pts=0.9996`）会人为压低 $\delta_{\text{rel}}$，不能单独把低 $\delta_{\text{rel}}$ 当作几何更好。
5. **Lorentz 质心规约必须用 `float64`**：
   - 在大曲率 $c=5.0$、$B=1$ 边界情况下，float32 `lorentz_centroid` 会发生灾难性抵消（误差超 `1e-5`）；已在 `models/lorentz.py` 改为 `float64` 内部规约后转回 `.float()`。
6. **避免把模态级蕴含锥做成互相矛盾或与质心重叠的双向强约束**：
   - 双曲蕴含锥是偏序关系，不能同时约束 `point ⊂ text` 与 `text ⊂ point`；在 `UniHierPoint`（`v21–v24`）中也验证过 per-class 锥与类质心对齐会双重过约束。另外 `text_token_part` 在原代码中未接入 `cal_entail_loss`，若强加 `text ⊐ text_part` 会直接与 `csc_text_part`（向冻结 MERU 对齐）冲突。

### B. 评测脚本、跨模态检索与论文口径类（含 `UniHierPoint` 踩坑警示）
7. **分清“384 维欧氏下游微调”与“512 维双曲表示本身”**：
   - ModelNet / Few-shot / ShapeNetPart 下游均会丢弃 `pts_proj / img_proj / text_proj / curv`，仅继承 384 维 `MAE_encoder`；因此公式 5 修复在 512 维双曲表示（蕴含锥、方向多样性、SAE 解耦、跨模态检索）上是决定性改进，而在全量欧氏微调上的涨幅预期应保持客观理性（若想在下游充分释放双曲几何优势，应接双曲任务头或直接做 512 维零样本/检索评测）。
8. **`mask_config_block=True`（完整点云）vs `False`（60% 掩码点云）不可混测**：
   - 早期复现曾在 `mask_config_block=False` 下测到原版 `meru_withHyploss2` 点云半径 `0.657`，误以为介于 `0.620` 与 `0.686` 之间；实际那是掩码后的 `pts_part`（`0.657`），而完整点云 `pts_whole = 0.687 > img_tok = 0.686` 已经倒挂。
9. **Zero-shot 文本编码严防 Double-prompt-wrap Bug**（源自 `UniHierPoint` 2026-06-12 复盘）：
   - MERU 封装的 `encode_text` 若默认 `use_prompts=True`，会对已带模板的句子二次套壳成 `"a photo of a A 3D model of a airplane.."`。后续使用 `runner_zeroshot_meru.py` 或自写检索脚本前，**务必确认只套一次模板且训练/测试大小写与句号一致**；且 `runner_zeroshot_meru.py` 需要配置中存在 `config.modelx`，`runner_svm.py` 第 52 行硬编码了 `experiments/base/pretrain/`（需注意路径为 `base_meru`）。
10. **Zero-shot T→P 检索两大陷阱**（源自 `UniHierPoint` 复盘）：
    - **GT 索引错误**：T→P 相似度矩阵为 `(C, N)`（类别 × 点云），GT 必须是每个类对应的**点云索引集合**（top-K 命中该类任一点云即算命中），绝不能写成类编号 `[0..C-1]`。
    - **数据集类别覆盖缺口**：ModelNet40 的 40 类中仅约 22 类在 ShapeNet-55 预训练中出现过，约 18 类完全未见；做跨数据集 Zero-shot 时需拆开统计“重叠类”与“未见类”。
11. **SAE 稀疏惩罚 `l1_coef` 标度陷阱**：
    - 半径 `~0.68` 的 512 维特征单维幅值仅 `~0.024`，`l1_coef=1e-2` 惩罚偏重（高频激活原子仅 `1.29%` vs 论文口述 ~30%）；若要复现论文 Fig. 3 约 30% 激活区，基于已缓存的 `feats.pt` 扫 `l1_coef ∈ {1e-3, 3e-4, 1e-4}` 仅需 ~15 秒。
12. **ModelNet40 准确率离散量化**：
    - ModelNet40 测试集固定 **2,468** 样本，准确率最小步长 `1/2468 ≈ 0.0405%`（如 `92.7877% = 2290/2468`、`4.0519% = 100/2468`），两个模型撞到小数点后四位完全相同属正常离散现象。

### C. 服务器、性能与工程运维类
13. **禁用 `--amp` (BF16)**：PyTorch 1.13.1 + CUDA 11.7 + RTX 4090 上 BF16 会把单 batch 从 `0.517 s` 拖慢至 `2.544 s`（慢 5×）；只开 `--fast_teacher`。
14. **避开拥堵的机械盘 `/DataDisk2` (`/dev/sdb`) 与过多常驻 Worker**：
    - `/dev/sdb` 多用户争抢严重（`w_await` 可飙至 `768–1413 ms`），训练 ShapeNet-55 务必读 `/DataDisk1/public/ShapeNet55-34/`（`/dev/sda`，已校验 `52,468` 条 `miss_pc=0, miss_img=0`）。
    - 主训练用 `--num_workers 16`（8 workers 在缓存热态下仍受 PNG 解码 + `RandAugmentMC` 拖慢至 `9.6 min/epoch`，16 workers 可稳定在 `~5.0 min/epoch`），同时保持验证集 `persistent_workers=False` 防止内存池挤出页缓存。
15. **显存控制与多用户防 OOM**：
    - 启动前先 `nvidia-smi` 查其他用户占用；附加 `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128` 可将预训练缓存显存从 `~20.2 GB` 压低至 `~16.7–17.2 GB`。
    - 多模型加载在同一进程时（如 `verify_hierarchy.py`），克隆 `curv / *_alpha` 防参数共享污染。
16. **写盘节流与 Voting 排程**：
    - 预训练开启 `skip_frozen_teacher=True` 且仅在 `val_freq` 存 `ckpt-last`；微调每 10 epoch 存 `ckpt-last`；Few-shot 40 folds 必加 `NO_SAVE_CKPT=1`。
    - `main.py --test` 会跑 **`300 × 10 = 3,000` 轮** ModelNet Voting（约 1.5–2h），务必排在主训练队列末尾，不要挡住后续微调任务。
17. **进程管理与同步防误伤**：
    - **严禁使用 `pkill -f` 或 `grep | kill`** 停单任务（极易匹配到 SSH 命令行或 `tmux` server 误杀另一张卡的任务）；停单任务一律用 **`tmux kill-window -t hyp_centroid_fix:<window>`**，续跑日志用 `tee -a`。
    - `.git` 与 `experiments/` 仅存于 `4090`，本机改代码后务必 `mutagen sync flush server-codespace` 再操作远端；远端 Python 3.7 脚本中避免 f-string 花括号内含反斜杠或同种引号。
    - `runner_pretrain.py` 日志打印的 `lr` 是空分组 `param_groups[0]`（`10 * lr`，峰值 `0.005`），实际主干学习率为其 1/10（峰值 `0.0005`），属原代码打印习惯而非超参错误。
    - 连接 `4090` 需本机开启 VPN；若出现 `Connection closed by 58.198.176.200 port 22` 或超时，优先核查 VPN，服务端 `tmux` 任务不受断连影响。
