"""Push unified flagship TTH-v4.0 package to `lollofam/Inkling-2-Mini-TTH-Decision` on Hugging Face ($0.00 GPU).

Stages:
  - Code & docs: `inkling_tth.py`, `system1_lab.py`, `decision_index_engine.py`,
    `fast_tth_engine.py`, `jevbench_tth_provider.py`, `requirements.txt`, `LICENSE`, `README.md`
  - Charts (binary PNG): `assets/di03_leaderboard.png`, `assets/thinking_on_gains.png`, `assets/progression_calibration.png`
  - Verified v4.0 result JSONs:
      results/di03_full_v40_results.json
      results/di03_stratified_v40_results.json
      results/v40_step150_eval_summary.json
      results/di03_length_audit.json
  - Exact 7-stage LoRA chain from Modal volume `tth-v3-vol`:
      adapters/01_v2_1/  <- /vol/tth_v2_1_repo/lora_l6_17/
      adapters/02_v3/    <- /vol/tth_v3_s1_final/lora_l0_17/
      adapters/03_v35/   <- /vol/tth_v35_final/lora_l0_17/
      adapters/04_v36/   <- /vol/tth_v36_final/lora_l0_17/
      adapters/05_v37/   <- /vol/tth_v37_final/lora_l0_17/
      adapters/06_v38/   <- /vol/tth_v38_final/lora_l0_17/
      adapters/07_v40/   <- /vol/tth_v40_final/lora_l0_17/
  - Head & calibration:
      head.pt              <- /vol/tth_v40_final/head.pt
      calibration_v40.json <- /vol/tth_v40_final/calibration_v40.json

Usage:
  modal run modal_v3/push_hf_decision.py
"""

from __future__ import annotations

import modal

APP_NAME = "inkling-tth-decision-hf-push"
app = modal.App(APP_NAME)
vol = modal.Volume.from_name("tth-v3-vol", create_if_missing=True)

image = (
    modal.Image.from_registry("pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel")
    .pip_install("huggingface_hub>=0.34.0", "safetensors>=0.4.5", "peft>=0.14.0")
    .env({"PYTHONUNBUFFERED": "1"})
)


@app.function(image=image, cpu=4, memory=16384, timeout=900, volumes={"/vol": vol})
def push_to_hf(
    hf_token: str,
    text_files: dict[str, str],
    binary_files: dict[str, bytes],
    repo_id: str = "lollofam/Inkling-2-Mini-TTH-Decision",
) -> dict:
    import shutil
    from pathlib import Path

    import torch
    from huggingface_hub import HfApi

    stage = Path("/tmp/hf_decision_stage")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)

    # 1. Write code, docs, and verified eval JSONs
    for rel_path, content in text_files.items():
        dst = stage / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")

    # 2. Write binary chart PNGs
    for rel_path, data in binary_files.items():
        dst = stage / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        print(f"Staged binary {rel_path} ({len(data)} bytes)", flush=True)

    # 3. Copy exact 7-stage LoRA chain
    chain = [
        ("adapters/01_v2_1", Path("/vol/tth_v2_1_repo/lora_l6_17")),
        ("adapters/02_v3", Path("/vol/tth_v3_s1_final/lora_l0_17")),
        ("adapters/03_v35", Path("/vol/tth_v35_final/lora_l0_17")),
        ("adapters/04_v36", Path("/vol/tth_v36_final/lora_l0_17")),
        ("adapters/05_v37", Path("/vol/tth_v37_final/lora_l0_17")),
        ("adapters/06_v38", Path("/vol/tth_v38_final/lora_l0_17")),
        ("adapters/07_v40", Path("/vol/tth_v40_final/lora_l0_17")),
    ]
    for dst_rel, src in chain:
        assert src.exists(), f"Missing adapter directory: {src}"
        shutil.copytree(src, stage / dst_rel)
        print(f"Staged {dst_rel} <- {src} ({len(list((stage / dst_rel).iterdir()))} files)", flush=True)

    # 4. Copy head.pt with explicit metadata flags
    head_src = Path("/vol/tth_v40_final/head.pt")
    assert head_src.exists(), f"Missing head checkpoint: {head_src}"
    ckpt = torch.load(str(head_src), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        ckpt = {"head_state_dict": ckpt}
    ckpt["full_attention_bidirectional"] = True
    ckpt["version"] = "tth-v4.0-decision"
    ckpt["loop_core_end_layer"] = 17
    torch.save(ckpt, stage / "head.pt")
    print(f"Staged head.pt ({(stage / 'head.pt').stat().st_size / (1024*1024):.1f} MB)", flush=True)

    # 5. Copy calibration_v40.json
    cal_src = Path("/vol/tth_v40_final/calibration_v40.json")
    assert cal_src.exists(), f"Missing calibration file: {cal_src}"
    shutil.copy2(cal_src, stage / "calibration_v40.json")
    print("Staged calibration_v40.json", flush=True)

    # 5b. Copy v3.9 SoT think_adapter LoRA if present
    think_src = Path("/vol/tth_v39_gen/lora")
    assert think_src.exists(), f"Missing think_adapter directory: {think_src}"
    shutil.copytree(think_src, stage / "think_adapter")
    print(f"Staged think_adapter <- {think_src} ({len(list((stage / 'think_adapter').iterdir()))} files)", flush=True)

    # 6. Upload folder to Hugging Face Hub
    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    commit_info = api.upload_folder(
        folder_path=str(stage),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Release Inkling-2-Mini-TTH-Decision (TTH-v4.0): 16k FlexAttention, max_logit_ood_gate, SoT-TokenSkip, Full 49/49 DI 0.3 verified",
    )
    url = str(getattr(commit_info, "commit_url", f"https://huggingface.co/{repo_id}"))
    print(f"=== PUSHED TO HF: {url} ===", flush=True)
    return {
        "repo_id": repo_id,
        "commit_url": url,
        "files_staged": sorted(str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file()),
    }


@app.function(image=image, cpu=2, memory=8192, timeout=600, volumes={"/vol": vol})
def verify_and_push_think_adapter(
    hf_token: str,
    inkling_tth_src: str,
    repo_id: str = "lollofam/Inkling-2-Mini-TTH-Decision",
) -> dict:
    import copy
    import shutil
    import tempfile
    from pathlib import Path

    import torch
    import torch.nn as nn
    from huggingface_hub import CommitOperationAdd, HfApi
    from peft import LoraConfig, PeftModel, get_peft_model

    # 1. Exact PEFT multi-adapter parity unit test (heterogeneous LoRAs vs sequential merge_and_unload)
    torch.manual_seed(42)

    class ToyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.l0 = nn.Linear(16, 16, bias=False)
            self.l1 = nn.Linear(16, 16, bias=False)

        def forward(self, x):
            return self.l1(self.l0(x))

    base_orig = ToyNet().eval()
    x = torch.randn(3, 16)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # s1_0 targets l1 only; s1_1 targets l0 and l1; think targets l0 only
        m0 = get_peft_model(copy.deepcopy(base_orig), LoraConfig(r=4, lora_alpha=8, target_modules=["l1"]))
        with torch.no_grad():
            for n, p in m0.named_parameters():
                if "lora_B" in n:
                    p.normal_(0, 0.2)
        m0.save_pretrained(td_p / "s1_0")

        m1 = get_peft_model(copy.deepcopy(base_orig), LoraConfig(r=4, lora_alpha=8, target_modules=["l0", "l1"]))
        with torch.no_grad():
            for n, p in m1.named_parameters():
                if "lora_B" in n:
                    p.normal_(0, 0.2)
        m1.save_pretrained(td_p / "s1_1")

        mt = get_peft_model(copy.deepcopy(base_orig), LoraConfig(r=4, lora_alpha=8, target_modules=["l0"]))
        with torch.no_grad():
            for n, p in mt.named_parameters():
                if "lora_B" in n:
                    p.normal_(0, 0.3)
        mt.save_pretrained(td_p / "think")

        # Reference A: sequential merge_and_unload for s1_0 + s1_1
        ref_s1 = PeftModel.from_pretrained(copy.deepcopy(base_orig), str(td_p / "s1_0"), is_trainable=False).merge_and_unload()
        ref_s1 = PeftModel.from_pretrained(ref_s1, str(td_p / "s1_1"), is_trainable=False).merge_and_unload()
        with torch.no_grad():
            y_ref_s1 = ref_s1(x)

        # Reference B: clean base + think
        ref_think = PeftModel.from_pretrained(copy.deepcopy(base_orig), str(td_p / "think"), is_trainable=False).merge_and_unload()
        with torch.no_grad():
            y_ref_think = ref_think(x)

        # Under test: non-destructive multi-adapter switching
        pm = PeftModel.from_pretrained(copy.deepcopy(base_orig), str(td_p / "s1_0"), adapter_name="s1_0", is_trainable=False)
        pm.load_adapter(str(td_p / "s1_1"), adapter_name="s1_1", is_trainable=False)
        pm.load_adapter(str(td_p / "think"), adapter_name="think", is_trainable=False)
        pm.base_model.set_adapter(["s1_0", "s1_1"])
        pm.eval()
        with torch.no_grad():
            y_s1 = pm(x)
        pm.base_model.set_adapter("think")
        with torch.no_grad():
            y_think = pm(x)
        pm.base_model.set_adapter(["s1_0", "s1_1"])
        with torch.no_grad():
            y_s1_again = pm(x)

    diff_s1 = float((y_s1 - y_ref_s1).abs().max().item())
    diff_think = float((y_think - y_ref_think).abs().max().item())
    diff_restore = float((y_s1_again - y_ref_s1).abs().max().item())
    print(f"[PARITY] max_diff s1={diff_s1:.2e} | think={diff_think:.2e} | restore={diff_restore:.2e}", flush=True)
    assert diff_s1 < 1e-5, f"Stacked set_adapter mismatch: {diff_s1}"
    assert diff_think < 1e-5, f"Think adapter bleed detected: {diff_think}"
    assert diff_restore < 1e-5, f"Restore s1 mismatch: {diff_restore}"

    # 2. Verify /vol/tth_v39_gen/lora exists and upload think_adapter/ + inkling_tth.py
    think_src = Path("/vol/tth_v39_gen/lora")
    assert (think_src / "adapter_config.json").exists(), f"Missing {think_src}/adapter_config.json"
    assert (think_src / "adapter_model.safetensors").exists(), f"Missing {think_src}/adapter_model.safetensors"

    stage = Path("/tmp/hf_think_stage")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "inkling_tth.py").write_text(inkling_tth_src, encoding="utf-8")
    shutil.copytree(think_src, stage / "think_adapter")

    ops = [CommitOperationAdd(path_in_repo="inkling_tth.py", path_or_fileobj=str(stage / "inkling_tth.py"))]
    uploaded = ["inkling_tth.py"]
    for f in sorted((stage / "think_adapter").iterdir()):
        if f.is_file():
            rel = f"think_adapter/{f.name}"
            ops.append(CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(f)))
            uploaded.append(rel)

    api = HfApi(token=hf_token)
    info = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message="Add v3.9 SoT-TokenSkip think_adapter/ LoRA and non-destructive multi-adapter switching in inkling_tth.py",
    )
    url = str(getattr(info, "commit_url", f"https://huggingface.co/{repo_id}"))
    print(f"=== PUSHED THINK ADAPTER: {url} ===", flush=True)
    return {
        "repo_id": repo_id,
        "commit_url": url,
        "uploaded": uploaded,
        "parity": {"s1_max_diff": diff_s1, "think_max_diff": diff_think, "restore_max_diff": diff_restore},
    }


@app.function(image=image, cpu=4, memory=16384, timeout=900, volumes={"/vol": vol})
def collapse_and_push_single_adapter(
    hf_token: str,
    repo_id: str = "lollofam/Inkling-2-Mini-TTH-Decision",
) -> dict:
    import json
    import math
    import shutil
    from pathlib import Path

    import torch
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
    from safetensors.torch import load_file, save_file

    chain = [
        ("01_v2_1", Path("/vol/tth_v2_1_repo/lora_l6_17")),
        ("02_v3", Path("/vol/tth_v3_s1_final/lora_l0_17")),
        ("03_v35", Path("/vol/tth_v35_final/lora_l0_17")),
        ("04_v36", Path("/vol/tth_v36_final/lora_l0_17")),
        ("05_v37", Path("/vol/tth_v37_final/lora_l0_17")),
        ("06_v38", Path("/vol/tth_v38_final/lora_l0_17")),
        ("07_v40", Path("/vol/tth_v40_final/lora_l0_17")),
    ]

    stages = []
    all_mods: dict[str, tuple[int, int]] = {}  # mod_prefix -> (in_dim, out_dim)
    for tag, src in chain:
        cfg = json.loads((src / "adapter_config.json").read_text(encoding="utf-8"))
        sd = load_file(str(src / "adapter_model.safetensors"))
        r = int(cfg["r"])
        alpha = float(cfg["lora_alpha"])
        use_rslora = bool(cfg.get("use_rslora", False))
        scale = alpha / math.sqrt(r) if use_rslora else alpha / r

        mod_pairs = {}
        for k in sd:
            if k.endswith(".lora_A.weight"):
                pref = k[: -len(".lora_A.weight")]
                bk = f"{pref}.lora_B.weight"
                assert bk in sd, f"Missing {bk} in {tag}"
                a_t = sd[k]
                b_t = sd[bk]
                assert a_t.shape[0] == r and b_t.shape[1] == r, f"Rank mismatch in {tag}/{pref}: {a_t.shape}, {b_t.shape}, r={r}"
                dims = (int(a_t.shape[1]), int(b_t.shape[0]))
                if pref in all_mods:
                    assert all_mods[pref] == dims, f"Shape mismatch on {pref}: {all_mods[pref]} vs {dims}"
                else:
                    all_mods[pref] = dims
                mod_pairs[pref] = (a_t, b_t)
        print(f"[STAGE {tag}] r={r} alpha={alpha} rslora={use_rslora} scale={scale:.6f} mods={len(mod_pairs)}", flush=True)
        stages.append((tag, cfg, r, scale, mod_pairs))

    R_total = sum(st[2] for st in stages)
    print(f"[COLLAPSE] Total union modules={len(all_mods)} | R_total={R_total}", flush=True)

    # Check target_modules and layers_to_transform consistency
    base_cfg = dict(stages[-1][1])
    if all(isinstance(st[1].get("target_modules"), list) for st in stages):
        tmods = sorted({m for st in stages for m in st[1]["target_modules"]})
        base_cfg["target_modules"] = tmods
    else:
        print(f"[WARN] Non-list target_modules seen: {[type(st[1].get('target_modules')).__name__ for st in stages]}", flush=True)
    if any(st[1].get("layers_to_transform") is not None for st in stages):
        layers_union = sorted({int(x) for st in stages for x in (st[1].get("layers_to_transform") or [])})
        if layers_union:
            base_cfg["layers_to_transform"] = layers_union

    out_sd: dict[str, torch.Tensor] = {}
    max_diff_fp32 = 0.0
    max_diff_bf16 = 0.0
    for pref, (in_dim, out_dim) in sorted(all_mods.items()):
        a_parts = []
        b_parts = []
        dw_ref = torch.zeros((out_dim, in_dim), dtype=torch.float32)
        for _tag, _cfg, r, scale, mod_pairs in stages:
            if pref in mod_pairs:
                a_i = mod_pairs[pref][0].to(dtype=torch.float32)
                b_i = mod_pairs[pref][1].to(dtype=torch.float32)
                a_parts.append(a_i)
                b_parts.append(b_i * scale)
                dw_ref.addmm_(b_i, a_i, alpha=scale)
            else:
                a_parts.append(torch.zeros((r, in_dim), dtype=torch.float32))
                b_parts.append(torch.zeros((out_dim, r), dtype=torch.float32))
        a_cat = torch.cat(a_parts, dim=0)  # [R_total, in_dim]
        b_cat = torch.cat(b_parts, dim=1)  # [out_dim, R_total]
        dw_fp32 = b_cat @ a_cat
        d_fp32 = float((dw_fp32 - dw_ref).abs().max().item())
        if d_fp32 > max_diff_fp32:
            max_diff_fp32 = d_fp32

        a_bf16 = a_cat.to(dtype=torch.bfloat16).contiguous()
        b_bf16 = b_cat.to(dtype=torch.bfloat16).contiguous()
        dw_bf16 = (b_bf16.float() @ a_bf16.float())
        d_bf16 = float((dw_bf16 - dw_ref).abs().max().item())
        if d_bf16 > max_diff_bf16:
            max_diff_bf16 = d_bf16

        out_sd[f"{pref}.lora_A.weight"] = a_bf16
        out_sd[f"{pref}.lora_B.weight"] = b_bf16

    print(f"[PARITY ALL {len(all_mods)} MODS] max_diff_fp32={max_diff_fp32:.3e} | max_diff_bf16={max_diff_bf16:.3e}", flush=True)
    assert max_diff_fp32 < 1e-5, f"FP32 parity failed: {max_diff_fp32}"
    assert max_diff_bf16 < 5e-3, f"BF16 parity exceeded 5e-3: {max_diff_bf16}"

    stage_dir = Path("/tmp/hf_single_adapter_stage")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    (stage_dir / "adapter").mkdir(parents=True, exist_ok=True)

    base_cfg["r"] = R_total
    base_cfg["lora_alpha"] = R_total
    base_cfg["use_rslora"] = False
    base_cfg["lora_dropout"] = 0.0
    (stage_dir / "adapter" / "adapter_config.json").write_text(json.dumps(base_cfg, indent=2), encoding="utf-8")
    save_file(out_sd, str(stage_dir / "adapter" / "adapter_model.safetensors"))
    adapter_mb = (stage_dir / "adapter" / "adapter_model.safetensors").stat().st_size / (1024 * 1024)
    print(f"[STAGED] adapter/adapter_model.safetensors ({adapter_mb:.1f} MB)", flush=True)

    # Atomic HF commit: add adapter/* and delete all legacy adapters/*
    api = HfApi(token=hf_token)
    existing = api.list_repo_files(repo_id=repo_id, repo_type="model")
    ops = [
        CommitOperationAdd(
            path_in_repo="adapter/adapter_config.json",
            path_or_fileobj=str(stage_dir / "adapter" / "adapter_config.json"),
        ),
        CommitOperationAdd(
            path_in_repo="adapter/adapter_model.safetensors",
            path_or_fileobj=str(stage_dir / "adapter" / "adapter_model.safetensors"),
        ),
    ]
    deleted = []
    for f in sorted(existing):
        if f.startswith("adapters/"):
            ops.append(CommitOperationDelete(path_in_repo=f))
            deleted.append(f)

    info = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message=f"Collapse 7-stage LoRA chain into single exact adapter/ (R={R_total}, max_diff_fp32={max_diff_fp32:.2e})",
    )
    url = str(getattr(info, "commit_url", f"https://huggingface.co/{repo_id}"))
    oid = str(getattr(info, "oid", url.rsplit("/", 1)[-1]))
    final_files = sorted(api.list_repo_files(repo_id=repo_id, repo_type="model"))
    print(f"=== ATOMIC COMMIT DONE: {url} (deleted {len(deleted)} legacy files) ===", flush=True)
    return {
        "repo_id": repo_id,
        "commit_url": url,
        "commit_oid": oid,
        "R_total": R_total,
        "n_modules": len(all_mods),
        "adapter_mb": round(adapter_mb, 2),
        "max_diff_fp32": max_diff_fp32,
        "max_diff_bf16": max_diff_bf16,
        "deleted_count": len(deleted),
        "final_files": final_files,
    }


@app.local_entrypoint()
def main(repo_id: str = "lollofam/Inkling-2-Mini-TTH-Decision", think_only: bool = False, collapse_only: bool = False):
    import json
    import os
    from pathlib import Path

    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        for cand in (
            Path.home() / ".cache/huggingface/token",
            Path("/home/lorenzo/.cache/huggingface/token"),
        ):
            if cand.exists():
                tok = cand.read_text(encoding="utf-8").strip()
                if tok:
                    break
    if not tok:
        raise RuntimeError("HF_TOKEN not found in env or ~/.cache/huggingface/token")

    root = Path(".")
    if collapse_only:
        res = collapse_and_push_single_adapter.remote(tok, repo_id=repo_id)
        print(json.dumps(res, indent=2))
        return
    if think_only:
        res = verify_and_push_think_adapter.remote(tok, (root / "inkling_tth.py").read_text(encoding="utf-8"), repo_id=repo_id)
        print(json.dumps(res, indent=2))
        return
    text_map = {
        "inkling_tth.py": root / "inkling_tth.py",
        "system1_lab.py": root / "system1_lab.py",
        "decision_index_engine.py": root / "decision_index_engine.py",
        "fast_tth_engine.py": root / "fast_tth_engine.py",
        "jevbench_tth_provider.py": root / "jevbench_tth_provider.py",
        "requirements.txt": root / "requirements.txt",
        "LICENSE": root / "LICENSE",
        "README.md": root / "README.md",
        "results/di03_full_v40_results.json": root / "modal_v3/di03_full_v40_results.json",
        "results/di03_stratified_v40_results.json": root / "modal_v3/di03_stratified_v40_results.json",
        "results/v40_step150_eval_summary.json": root / "modal_v3/v40_step150_eval_summary.json",
        "results/di03_length_audit.json": root / "modal_v3/di03_length_audit.json",
    }
    text_payload = {}
    for dst_rel, src in text_map.items():
        if src.exists():
            text_payload[dst_rel] = src.read_text(encoding="utf-8")
        else:
            print(f"[WARN] Missing optional local file: {src}")

    binary_map = {
        "assets/di03_leaderboard.png": root / "assets/di03_leaderboard.png",
        "assets/thinking_on_gains.png": root / "assets/thinking_on_gains.png",
        "assets/progression_calibration.png": root / "assets/progression_calibration.png",
    }
    binary_payload = {}
    for dst_rel, src in binary_map.items():
        assert src.exists(), f"Missing required chart: {src}"
        binary_payload[dst_rel] = src.read_bytes()

    res = push_to_hf.remote(tok, text_payload, binary_payload, repo_id=repo_id)
    print(json.dumps(res, indent=2))
