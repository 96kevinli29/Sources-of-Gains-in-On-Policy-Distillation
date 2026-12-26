#!/usr/bin/env python
"""把 verl 检查点里的 hf_model 转成 models/ 下的自持模型（fp32 → bf16）。

为什么转 bf16：
  verl 存的是 fp32 主权重（4B → 15G / 4 分片），但 config.json 写的是
  torch_dtype=bfloat16，vLLM 用 dtype="auto" 加载时**本来就会转成 bf16**。
  所以存 bf16 与存 fp32 在评测上逐位相同，而体积减半、格式与
  models/Qwen3-*-ColdStart（BF16）一致。
  fp32 主权重只对断点续训有意义 —— 我们没存 optimizer，续训本就不可能。

为什么自持副本而不是软链接：
  2026-09-05 事故：models/Qwen3-*-ColdStart 曾是指向 ckpts/ 的软链接，
  清理 ckpts/ 时三个基线一起丢了。产物必须能独立于检查点存活。

流式转换，峰值内存约等于单个分片，不是整个模型。

用法:
    python scripts/data/ckpt_to_model.py \\
        --src ckpts/A_A1_4b_s1/global_step_142/actor/huggingface \\
        --dst models/Qwen3-4B-OPD-142steps-s1
    加 --verify-only 只校验已转好的目录。
"""
import argparse, glob, json, os, shutil, struct, sys, collections


def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def dtypes_of(d):
    c = collections.Counter()
    for p in sorted(glob.glob(f"{d}/*.safetensors")):
        for k, v in st_header(p).items():
            if k != "__metadata__":
                c[v["dtype"]] += 1
    return c


def n_params(d):
    tot = 0
    for p in sorted(glob.glob(f"{d}/*.safetensors")):
        for k, v in st_header(p).items():
            if k != "__metadata__":
                n = 1
                for s in v["shape"]:
                    n *= s
                tot += n
    return tot


def verify(dst, expect_params=None, expect_eos=None):
    bad = []
    need = ["config.json", "generation_config.json", "tokenizer.json",
            "tokenizer_config.json", "model.safetensors.index.json"]
    for f in need:
        if not os.path.exists(f"{dst}/{f}"):
            bad.append(f"缺 {f}")
    idx_p = f"{dst}/model.safetensors.index.json"
    if os.path.exists(idx_p):
        idx = json.load(open(idx_p))
        files = set(idx["weight_map"].values())
        for f in sorted(files):
            if not os.path.exists(f"{dst}/{f}"):
                bad.append(f"index 指向的 {f} 不存在")
        # 索引里的每个权重名都要真的在某个分片里
        present = set()
        for p in sorted(glob.glob(f"{dst}/*.safetensors")):
            present |= {k for k in st_header(p) if k != "__metadata__"}
        missing = set(idx["weight_map"]) - present
        if missing:
            bad.append(f"index 里有 {len(missing)} 个权重在分片中找不到，例: {sorted(missing)[:2]}")
        extra = present - set(idx["weight_map"])
        if extra:
            bad.append(f"分片里有 {len(extra)} 个权重不在 index 中，例: {sorted(extra)[:2]}")
    dt = dtypes_of(dst)
    if set(dt) != {"BF16"}:
        bad.append(f"dtype 不是纯 BF16: {dict(dt)}")
    npar = n_params(dst)
    if expect_params is not None and npar != expect_params:
        bad.append(f"参数量不符: {npar:,} vs 源 {expect_params:,}")
    c = json.load(open(f"{dst}/config.json"))
    g = json.load(open(f"{dst}/generation_config.json"))
    # A 层（SFT 系）用 im_end；E 层学生直接从裸 Base 起步、non-thinking，
    # eos 保持官方 Base 的 endoftext(151643)。两套约定都合法，靠 --expect-eos 显式声明，
    # 不做"默认放行"—— 2026-09-05 就是 eos 校验被静默吞掉才导出了错模型。
    cfg_eos, gen_eos = (expect_eos or ("im_end") ) , None
    if expect_eos == "endoftext":
        want_cfg, want_gen = 151643, [151643]
    else:
        want_cfg, want_gen = 151645, [151645, 151643]
    if c.get("eos_token_id") != want_cfg or g.get("eos_token_id") not in (want_gen, want_cfg):
        bad.append(f"eos 不对: cfg={c.get('eos_token_id')} gen={g.get('eos_token_id')}"
                   f" —— 期望 cfg={want_cfg} gen={want_gen}"
                   f"（--expect-eos={expect_eos or 'im_end'}）")
    return bad, npar, dict(dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src"); ap.add_argument("--dst", required=True)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--expect-eos", choices=["im_end", "endoftext"], default="im_end",
                    help="im_end=151645（A 层 SFT 系，默认）; endoftext=151643（E 层裸 Base）")
    a = ap.parse_args()

    if a.verify_only:
        bad, npar, dt = verify(a.dst, expect_eos=a.expect_eos)
        print(f"  {a.dst}: {npar/1e9:.2f}B 参数 {dt}")
        for b in bad:
            print(f"    ✗ {b}")
        sys.exit(1 if bad else 0)

    if not a.src:
        sys.exit("需要 --src")
    if os.path.exists(a.dst):
        sys.exit(f"❌ {a.dst} 已存在 —— 拒绝覆盖（改名或先删）")

    import torch
    from safetensors.torch import load_file, save_file

    src_params = n_params(a.src)
    src_dt = dtypes_of(a.src)
    print(f"  源: {src_params/1e9:.2f}B 参数 {dict(src_dt)}"
          f"  {sum(os.path.getsize(p) for p in glob.glob(a.src+'/*.safetensors'))/2**30:.1f} GiB")

    tmp = a.dst + ".partial"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)

    # 流式：一次一个分片
    shards = sorted(glob.glob(f"{a.src}/*.safetensors"))
    weight_map, total_bytes = {}, 0
    for i, p in enumerate(shards, 1):
        name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        sd = load_file(p)
        sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in sd.items()}
        save_file(sd, f"{tmp}/{name}", metadata={"format": "pt"})
        for k in sd:
            weight_map[k] = name
            total_bytes += sd[k].numel() * sd[k].element_size()
        print(f"    分片 {i}/{len(shards)} → {name}  ({os.path.getsize(f'{tmp}/{name}')/2**30:.2f} GiB)")
        del sd

    json.dump({"metadata": {"total_size": total_bytes}, "weight_map": weight_map},
              open(f"{tmp}/model.safetensors.index.json", "w"), indent=2)

    # 其余文件原样复制（config / tokenizer / chat_template 等）
    for f in sorted(os.listdir(a.src)):
        if f.endswith(".safetensors") or f == "model.safetensors.index.json":
            continue
        shutil.copy2(f"{a.src}/{f}", f"{tmp}/{f}")

    # config 里声明 bf16（本来就是 bfloat16，这里确保一致）
    cp = f"{tmp}/config.json"
    c = json.load(open(cp))
    c["torch_dtype"] = "bfloat16"
    json.dump(c, open(cp, "w"), indent=2)

    bad, npar, dt = verify(tmp, expect_params=src_params, expect_eos=a.expect_eos)
    if bad:
        print("  ❌ 校验未过，保留 .partial 供检查:")
        for b in bad:
            print(f"      {b}")
        sys.exit(1)
    os.rename(tmp, a.dst)
    sz = sum(os.path.getsize(f"{a.dst}/{f}") for f in os.listdir(a.dst)) / 2**30
    print(f"  ✓ {a.dst}  {npar/1e9:.2f}B 参数 {dt}  {sz:.1f} GiB  "
          f"(源 {sum(os.path.getsize(p) for p in glob.glob(a.src+'/*.safetensors'))/2**30:.1f} GiB)")


if __name__ == "__main__":
    main()
