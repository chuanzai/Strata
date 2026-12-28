# NemoChonk 双卡 V100（PEER-POOL）Decode 双流重叠修复与 1M 上下文修改说明

> 本文说明 `chuanzai/Strata` 在 Strata 0.2.44 / engine 0.1.96（基线提交 `3cc82e5a4`）之上针对
> **NemoChonk-Nano-95B-A7B（GGUF IQ3_S）+ 2× Tesla V100-SXM2-16GB（无 NVLink、PCIe PHB 拓扑）+ PEER-POOL** 的本地修改、
> 开关用法、实测数据与回滚方法。所有性能数字均为真实模型输出下实测（非跳过计算的探针）。

## 1. 改动一览与默认行为

本提交**不改变任何默认运行行为**：所有新增路径都由环境变量显式开启（默认全为关闭）。

修改文件（共 3 个 C++/CUDA 文件 + 本文档）：

- `engine/src/nemochonk/ncx/ncx_main.cu`
- `engine/src/nemochonk/ncx/ncx_peer.cu`
- `engine/src/nemochonk/ncx/ncx_peer.hpp`

环境变量开关汇总：

| 开关 | 默认值 | 作用 | 实测结论与推荐用法 |
|---|---|---|---|
| `NCX_PEER_OV=1` | 关（0） | `PEER-POOL` 下 `T <= 8`（decode / 投机 verify 窗口）启用 `st`（路由专家）与 `st2`（mixer 注意力 + 共享专家）双流重叠 | **推荐开启**：修复了原版重叠漏算 `peer->finish` 的数值错误，线上 HTTP decode **+8.6%**，投机接受数与基线逐整数一致 |
| `NCX_PEER_OV_PP=1` | 关（0） | `T > 8`（prefill chunk）在侧流跑 mixer + 共享专家，使用独立 cuBLAS handle / workspace / 反量化缓冲 | 实验保留，**不建议开启**：离线 bench prefill 快 ~3.2%，但线上 HTTP 60K 反慢 ~1%，且多占约 65 MiB 显存 |
| `NCX_PP_PEER=1` | 关（0，原版在 `peer` 下本就禁止 `prefill_super`） | 允许 layer-major `prefill_super` 在 peer 下运行，并由 GPU1 分担其静态专家（FP64 部分和回传） | 实验保留，**不建议开启**：借热池 arena 驱逐大量热专家，线上 prefill 反从 ~1230 跌到 ~1100 t/s |
| `NCX_PEER_POOL_DIRECT=1` | 关（0） | `PEER-POOL` 模式允许使用 mailbox 直通（`direct_`）通信 | 实验保留，**不建议开启**：数值与默认完全一致，但 PCIe PHB 下慢 3–4% |

## 2. 核心修复：`NCX_PEER_OV`（`T <= 8` decode / verify 双流重叠）

### 2.1 原版在双卡 PEER-POOL 下为什么不重叠、以及直接打开为什么错
1. `run_layer` 原有的 `ov` 条件带 `!peer` 和 `acfg.shortcut_overlap`（Volta V100 的 arch 表中 `shortcut_overlap` 默认为 `false`），所以开启 `--peer-device 1 --peer-pool` 后 decode 完全不重叠。
2. 如果强行放开条件，NVIDIA 上 `NCX_MEGA_DEFAULT=true` 会让侧流 `shared_early(l)` 执行并把 `sh_early_done` 置为 `true`。
   原代码 `else if (l.ffn == 2 && sh_early_done)` 分支直接写出残差，**跳过了 `peer->finish`（GPU1 专家结果合并）和 routed `up` 投影**。
   未修复时实测 plain decode 虚涨到 94.1 t/s，但投机接受数从 181 崩到 8（`tau` 从 3.41 跌到 **1.03**），DMTP-5 整体吞吐反而跌到 65 t/s——属于典型漏算假提速。

### 2.2 修法（数值与原版贪心结果一致）
- 新增 `peer_ov` 条件：`NCX_PEER_OV=1 && peer && peer_pool && !tier.full && T <= 8 && st2`，豁免 `acfg.shortcut_overlap`，同时 `spec_tail` 加 `!peer` 保护。
- 在 `ov` fork 中，`st2` 依然执行 `mixer_body` + `shared_early`（共享专家在 `st2` 上与 `st` 的路由专家链重叠）。
- 修正 `else if (l.ffn == 2 && sh_early_done)` 分支：当 `peer` 非空时，在 `st` 等待 `ev_join`（`st2` 完成）之后，在 `st` 上补齐：
  `peer->finish(...)` → `nc_rmsnorm_bf16` → `bf16_linear(l.up, ...)` → 残差写出。
- `peer->dispatch` 本就在 fork 前由 `st` 发出，GPU1 计算自己那部分专家与 `st2` 上的 mixer 并行，不存在缓冲竞争（`M <= 8` 全走自定义 GEMV kernel，不用 cuBLAS workspace）。

### 2.3 实测数据（同脚本、同提示词、无探针）
硬件：11.8 服务器（Xeon E5-2698B v3 16C32T、DDR3、2× V100-SXM2-16GB PCIe PHB），模型 `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf`，DMTP-5 开启，`--ctx 1048576 --kv q8_0 --tmax 2048 --peer-device 1 --peer-pool`。

1. **离线 `spec`（3 轮交叉对比，`--max-prompts 3 --gen 256`）**：
   - plain decode：79.7 → **86.9 tok/s（+9.0%）**
   - DMTP-5 decode：143.6 → **152.6 tok/s（+6.4%）**
   - verify 窗口：14.6 ms → **13.3–13.4 ms/周期（-8.5%）**
   - 三个提示词的 `drafted/accepted` 与 `tau` 与基线**逐整数一致**（200/181 tau 3.41、196/182 tau 3.46、213/170 tau 2.98）。
2. **线上 HTTP OpenAI 服务（temp=0，4 轮交叉 `full` 测试，随机前缀防前缀缓存，1600 输出 token）**：
   - decode 均值：115.9 → **125.9 tok/s（+8.6%）**
   - 大海捞针全部答对（`pwd_ok=True`）。

## 3. 上下文从 512K 扩到 1M（不改源码逻辑，改配置即可）

模型原生 `context_length = 1048576`。在弹性 KV（CUDA VMM）下，`--ctx` 只决定虚拟地址空间上限，物理页按 2 MiB 粒度随上下文增长映射（`kv_max` 不从初始热专家池扣预算）。因此：

- **选 `--ctx 1048576 --kv q8_0`**：短/中上下文热池槽数几乎不变（4162 vs 4169，仅少 7 个），离线 25.4K / 50.4K prefill 1220.9 / 1154.9 t/s（与 512K 的 1221.0 / 1153.3 持平），decode T=1 88.9 vs 87.6 t/s。
- **不要用 `--kv q4_0` 扩容**：`q4_0` 反量化使 25.4K / 50.4K prefill 掉到 1183.2 / 1122.0 t/s（慢约 3%）。
- 实测 `1M + q8_0` 下 **583,640 tokens** 冷 prefill 成功，50% 深度处大海捞针密码正确；58.3 万上下文复用前缀缓存续写 TTFT 1.28s，decode 92.35 tok/s。超过 ~512K 继续增长时引擎会自动借用尾部热专家槽位映射 KV 物理页。

### 推荐的线上 config JSON 关键片段

```json
{
  "exe": "/home/chuanzai/ncx-custom/ncx",
  "env": { "NCX_PEER_OV": "1" },
  "args": [
    "--model", ".../NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf",
    "--ctx", "1048576",
    "--kv", "q8_0",
    "--tmax", "2048",
    "--peer-device", "1",
    "--peer-pool",
    "--dmtp5", ".../NemoChonk-Nano-95B-A7B-DMTP5.strata",
    "--vision", ".../NemoChonk-Nano-95B-A7B-Vision.strata",
    "--vision-mode", "cpu",
    "--conversation-cache-mib", "24576"
  ]
}
```

> `server.py` 支持 `exe` 写绝对路径。若直接替换官方 `strata-nemochonk` 二进制，注意与官方库目录的 RPATH/依赖关系；本仓库测试时采用独立目录放二进制 + 软链官方 `libcudart.so.12`、`libcublas.so.12`、`libcublasLt.so.12` 的方式（构建时 `CMAKE_INSTALL_RPATH="\$ORIGIN"`）。

## 4. 编译方法（Linux + CUDA 12.8 + sm_70）

在仓库根目录执行（本仓库内 NemoChonk CUDA 引擎子目录为 `engine/src/nemochonk`）：

```bash
cmake -G Ninja -S engine/src/nemochonk -B ~/ncx-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DNCX_FLEET_RPATH=OFF \
  -DCMAKE_BUILD_RPATH="\$ORIGIN" \
  -DCMAKE_INSTALL_RPATH="\$ORIGIN" \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON

export PATH=/usr/local/cuda-12.8/bin:$PATH
cmake --build ~/ncx-build --target ncx -j 24
# 产物：~/ncx-build/ncx（发布包打包时才改名为 strata-nemochonk）
mkdir -p ~/ncx-custom
cp ~/ncx-build/ncx ~/ncx-custom/
# 软链官方 0.1.96 cuda12 目录下的 libcudart.so.12 / libcublas.so.12 / libcublasLt.so.12 到 ~/ncx-custom/
```

修改 `ncx_main.cu` 后的增量编译约 4 分钟（cicc 单线程编译该 TU）。

## 5. 其他默认关闭的实验代码说明

### 5.1 `NCX_PP_PEER`（`prefill_dispatch`，GPU1 参与 layer-major super-batch prefill）
- 改动：`pp_begin` 在 `peer_lm`（显式 `NCX_PP_PEER=1`）时放行 `prefill_super`，`off_e` 排除 GPU1 常驻静态专家（`peer_own1`）；新增 `PeerExperts::prefill_dispatch` 在 `s1_` 流按 `tmax_` 子切片做 P2P 传 `ids/latent/wts` → 计算 `d_tab1_` 静态专家 → FP64 累加 `zacc1_` → P2P 写回 `d_lm_zpeer`；`st` 在 B3 前等 `prefill_done_event()` 并用 `k_pp_add_f64` 加进 `d_lm_zacc`。
- 注意：跨设备 CUDA event 归属创建时设备——`ev_pp_done_` 在 dev1 创建（`s1_` 记录），`ev_pp_in_` 在 dev0 创建（`st0` 记录）。
- 为什么默认关：借 ~3.84–4.19 GiB 超大批次 arena 驱逐 1710–1858 个热专家（42–46%），PCIe 均值仅 0.61 GB/s（prefill 本就卡在 GPU0 kernel 时间而非 PCIe），实测 prefill 掉到 1091–1124 t/s。

### 5.2 `NCX_PEER_OV_PP`（`T > 8` 侧流隔离 scratch）
- `ov_ctx=true` 时 `qlin` / `qlin_act` / `bf16_linear` / `trunk_f16` 使用独立的 `cb_ov`（8 MiB workspace）、`d_wscratch_ov`、`d_a16_ov`、`d_c32_ov`，绝不触碰 `st` 使用的 `cb`、`d_cublas_ws`、`d_wscratch`、`xs.a`、`xs.h`。
- 首次启用时用普通 `cudaMalloc` 一次性申请（总计约 60–65 MiB），显存不足时自动清理并永久关闭 `ov_pp`（优雅降级，不退出进程）。
- 仅在 `ov_ctx` 范围内生效，`dpar`（`st3` 并行 `down`）在 `peer_ov_pp` 下关闭以避免与 `st` 共享 `cb` workspace。
- 8K 提示词 `gen` 32 个贪心 token 与基线完全一致；但线上 HTTP 60K prefill 慢约 1%，故不用于生产。

## 6. 测试覆盖范围与未做事项

- **已在真机编译并运行**：Linux x86_64、CUDA 12.8、`sm_70`（2× Tesla V100-SXM2-16GB）。测试覆盖 `spec`、`bench`、`gen` CLI 子命令及线上 HTTP `serve` 长上下文与大海捞针。
- **未做**：未在 HIP / SYCL / Metal / Windows 后端编译或运行（新增 CUDA 代码位于 `ncx_main.cu` / `ncx_peer.cu` 的 CUDA 路径；`ncx_peer.cu` 本身为 CUDA 专用文件）；未跑 Golden-36 KLD，数值一致性以「同提示词投机接受序列逐整数一致 + 贪心 `gen` token 序列一致 + 大海捞针正确」验证。
- 严禁使用源码自带的 `NCX_PP_NOCOPY` 等跳过专家上传的探针参数评估性能（会输出错误 token）。
