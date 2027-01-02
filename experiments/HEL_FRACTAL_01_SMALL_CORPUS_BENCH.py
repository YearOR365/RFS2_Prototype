from __future__ import annotations

import hashlib
import json
import math
import random
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from experiments.HEL_FRACTAL_01_GENERATE import UTF8DecoderState, constrain_next_byte_logits
from experiments.HEL_FRACTAL_01_MODEL import HELFractalConfig, HELFractalModel, load_fractal_rfs2
from experiments.HEL_FRACTAL_01_ON_POLICY import build_on_policy_context, differentiable_next_byte_logits, fixed_validation_windows
from experiments.HEL_FRACTAL_01_TRAIN import FractalGraphFlow, normalize_validation_history, save_checkpoint, sample_windows
from rfs2.reader import RFS2Reader

SOURCE_URL = "https://raw.githubusercontent.com/nevmenandr/RSD/506c235531eaf8dc74303e36bed0f9448a509088/author/fiction/period/19-1/corpus/pushkin_povesti.txt"
SOURCE_COMMIT = "506c235531eaf8dc74303e36bed0f9448a509088"
SOURCE_BLOB_SHA1 = "bbd40f7669051944f7e0fc204d3a7825da974a0f"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_dataset(path: Path) -> bytes:
    req = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "HEL-small-corpus-trainability/1.0"})
    with urllib.request.urlopen(req, timeout=90) as response:
        payload = response.read(2 * 1024 * 1024 + 1)
    if len(payload) > 2 * 1024 * 1024:
        raise ValueError("Source exceeds the small-corpus size limit")
    blob_sha = hashlib.sha1(f"blob {len(payload)}\0".encode("ascii") + payload).hexdigest()
    if blob_sha != SOURCE_BLOB_SHA1:
        raise ValueError(f"Dataset source SHA mismatch: {blob_sha}")
    payload.decode("utf-8", errors="strict")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return payload


def prepare_data(payload: bytes, data_dir: Path) -> tuple[dict[str, Any], str]:
    text = payload.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    normalized = text.encode("utf-8")
    target = int(len(normalized) * 0.82)
    positions = [
        i for i in range(max(1, target - 8192), min(len(normalized) - 1, target + 8192))
        if normalized[i:i + 2] == b"\n\n"
    ]
    if not positions:
        raise RuntimeError("No paragraph boundary found near the requested split")
    split_at = min(positions, key=lambda i: abs(i - target)) + 2
    train, validation = normalized[:split_at], normalized[split_at:]
    if min(len(train), len(validation)) < 10000:
        raise RuntimeError("Train/validation split is too small")
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "train_ru.u8").write_bytes(train)
    (data_dir / "validation_ru.u8").write_bytes(validation)
    metadata = {
        "format": "HEL-FRACTAL-BYTE-DATA-v2",
        "source": {
            "description": "A. S. Pushkin, prose from the Russian Stylometric Dataset",
            "url": SOURCE_URL,
            "git_commit": SOURCE_COMMIT,
            "git_blob_sha1": SOURCE_BLOB_SHA1,
            "source_bytes": len(payload),
            "normalized_bytes": len(normalized),
            "split_policy": "single_document_contiguous_82_18_paragraph_boundary",
            "test_split_created": False,
        },
        "languages": {
            "ru": {
                "train": {"file": "train_ru.u8", "bytes": len(train), "sha256": sha256_bytes(train)},
                "validation": {"file": "validation_ru.u8", "bytes": len(validation), "sha256": sha256_bytes(validation)},
            }
        },
    }
    meta = data_dir / "metadata.json"
    meta.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata, sha256_file(meta)


def generate(model: HELFractalModel, prompt: str, *, seed: int, greedy: bool, strict: bool, byte_budget: int) -> dict[str, Any]:
    prompt_bytes = prompt.encode("utf-8")
    if len(prompt_bytes) + byte_budget > model.config.context_bytes:
        raise ValueError("Prompt plus continuation must fit inside the fixed model context")
    model.eval()
    state = model.new_stream_state()
    state.extend(prompt_bytes)
    decoder = UTF8DecoderState() if strict else None
    rng = torch.Generator(device=model.bit_atoms.device).manual_seed(seed)
    output = bytearray()
    with torch.inference_mode():
        for i in range(byte_budget):
            logits = model.next_byte_logits_from_state(state)[0].float()
            if decoder is not None:
                logits = constrain_next_byte_logits(logits, decoder, byte_budget - i)
            if greedy:
                value = int(torch.argmax(logits).item())
            else:
                logits = logits / 0.8
                top_values, _ = torch.topk(logits, min(24, logits.numel()))
                logits = logits.masked_fill(logits < top_values[-1], float("-inf"))
                value = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=rng).item())
            if decoder is not None:
                decoder.consume(value)
            output.append(value)
            state.append(value)
    if decoder is not None and not decoder.is_complete:
        raise RuntimeError("UTF-8 constrained generation stopped inside a code point")
    if strict:
        decoded = bytes(output).decode("utf-8", errors="strict")
        replacements, valid = 0, True
    else:
        decoded = bytes(output).decode("utf-8", errors="replace")
        replacements = decoded.count("\ufffd")
        try:
            bytes(output).decode("utf-8", errors="strict")
            valid = True
        except UnicodeDecodeError:
            valid = False
    max_run = run = 0
    previous = None
    for char in decoded:
        run = run + 1 if char == previous else 1
        previous = char
        max_run = max(max_run, run)
    return {
        "prompt": prompt,
        "text": decoded,
        "mode": ("greedy" if greedy else "sampled") + ("_strict_utf8" if strict else "_raw"),
        "valid_utf8": valid,
        "replacement_characters": replacements,
        "generated_bytes": len(output),
        "unique_bytes": len(set(output)),
        "unique_codepoints": len(set(decoded)),
        "max_repeated_codepoint_run": max_run,
        "seed": seed,
    }


def generation_probes(model: HELFractalModel, prompts: list[str], seed: int, byte_budget: int) -> list[dict[str, Any]]:
    rows = []
    for i, prompt in enumerate(prompts):
        rows.append(generate(model, prompt, seed=seed+i, greedy=True, strict=True, byte_budget=byte_budget))
        rows.append(generate(model, prompt, seed=seed+100+i, greedy=False, strict=True, byte_budget=byte_budget))
        rows.append(generate(model, prompt, seed=seed+200+i, greedy=False, strict=False, byte_budget=byte_budget))
    return rows


@torch.no_grad()
def evaluate(model: HELFractalModel, validation: torch.Tensor, *, count: int, batch_size: int, seed: int, rollin_steps: int, on_policy_weight: float) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    windows = fixed_validation_windows(
        validation, context_bytes=model.config.context_bytes,
        sample_count=count, seed=seed, device=model.bit_atoms.device,
    )
    rng = torch.Generator(device=model.bit_atoms.device).manual_seed(seed + 31)
    teacher_sum = on_policy_sum = 0.0
    seen = 0
    scales: dict[str, float] = {}
    try:
        for offset in range(0, len(windows), batch_size):
            batch = windows[offset:offset+batch_size]
            teacher, scale_losses = model.training_loss(batch)
            context = build_on_policy_context(
                model, batch, rollin_steps=min(rollin_steps, model.config.context_bytes-1),
                temperature=1.0, top_k=32, generator=rng,
            )
            on_policy = F.cross_entropy(differentiable_next_byte_logits(model, context), batch[:, -1].long())
            n = len(batch)
            teacher_sum += float(teacher.cpu()) * n
            on_policy_sum += float(on_policy.cpu()) * n
            seen += n
            for name, value in scale_losses.items():
                scales[name] = scales.get(name, 0.0) + float(value.cpu()) * n
    finally:
        model.train(was_training)
    teacher_mean, on_policy_mean = teacher_sum/seen, on_policy_sum/seen
    return {
        "teacher_forcing_ce": teacher_mean,
        "on_policy_ce": on_policy_mean,
        "composite": teacher_mean + on_policy_weight*on_policy_mean,
        "per_scale_teacher_forcing_ce": {key:value/seen for key,value in scales.items()},
        "windows": seen, "seed": seed, "rollin_steps": rollin_steps,
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Small-corpus HEL Fractal 0.2 trainability experiment")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/hel_small_corpus_run"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--on-policy-weight", type=float, default=0.10)
    parser.add_argument("--max-rollin-steps", type=int, default=4)
    parser.add_argument("--rollin-warmup-steps", type=int, default=500)
    parser.add_argument("--validation-samples", type=int, default=128)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20270102)
    parser.add_argument("--max-new-bytes", type=int, default=96)
    args = parser.parse_args()
    if min(args.steps,args.batch_size,args.eval_interval,args.rollin_warmup_steps)<=0:
        raise ValueError("steps, batch-size, eval-interval and warmup must be positive")
    if args.max_rollin_steps<1 or args.learning_rate<=0 or args.on_policy_weight<0:
        raise ValueError("Invalid training hyperparameters")

    torch.set_num_threads(min(2,torch.get_num_threads()))
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out=args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {out}")
    out.mkdir(parents=True,exist_ok=True)
    payload=download_dataset(out/"source"/"pushkin_povesti.txt")
    dataset_meta,manifest_sha=prepare_data(payload,out/"dataset")
    train_path,val_path=out/"dataset"/"train_ru.u8",out/"dataset"/"validation_ru.u8"
    train_info=dataset_meta["languages"]["ru"]["train"]
    val_info=dataset_meta["languages"]["ru"]["validation"]
    if sha256_file(train_path)!=train_info["sha256"] or sha256_file(val_path)!=val_info["sha256"]:
        raise RuntimeError("Prepared dataset SHA mismatch")
    train=torch.from_file(str(train_path),shared=False,size=train_path.stat().st_size,dtype=torch.uint8)
    validation=torch.from_file(str(val_path),shared=False,size=val_path.stat().st_size,dtype=torch.uint8)
    config=HELFractalConfig(context_bytes=128,width=128,center_shared_signal=True)
    model=HELFractalModel(config).cpu()
    if model.parameter_count()!=23425:
        raise RuntimeError("Unexpected HEL Fractal 0.2 parameter count")
    optim_cfg={"base_rule_lr_scale":0.5,"residual_lr_scale":0.5,"residual_l2":0.0005,"scale_coupling":0.002,"max_grad_norm":1.5}
    flow=FractalGraphFlow(**optim_cfg)

    val_text=val_path.read_text(encoding="utf-8")
    prompt_limit = config.context_bytes - args.max_new_bytes
    if prompt_limit < 24:
        raise ValueError("max-new-bytes leaves too little room for a useful prompt")
    prompts=[]
    for paragraph in (p.strip() for p in val_text.split("\n\n") if p.strip()):
        candidate=paragraph
        while candidate and len(candidate.encode("utf-8"))>prompt_limit:
            candidate=candidate[1:]
        if len(candidate.encode("utf-8"))>=24:
            prompts.append(candidate)
        if len(prompts)==4:
            break
    if len(prompts)<4:
        raise RuntimeError("Not enough held-out paragraphs for generation prompts")

    eval_args={"count":args.validation_samples,"batch_size":args.batch_size,"seed":args.seed+5000,"rollin_steps":args.max_rollin_steps,"on_policy_weight":args.on_policy_weight}
    print(f"source={len(payload)} bytes; train={len(train)}; validation={len(validation)}; params={model.parameter_count()}",flush=True)
    initial=evaluate(model,validation,**eval_args)
    initial_generation=generation_probes(model,prompts,args.seed+6000,args.max_new_bytes)

    history=[]
    best_composite=float("inf")
    best_step=0
    best_teacher=float("inf")
    bytes_seen=0
    checkpoint_dir=out/"checkpoints"
    train_cfg={"device":"cpu","seed":args.seed,"steps":args.steps,"batch_size":args.batch_size,"learning_rate":args.learning_rate,"training_method":"mixed_teacher_forcing_generated_suffix_rollin_v1","on_policy_weight":args.on_policy_weight,"max_rollin_steps":args.max_rollin_steps,"rollin_warmup_steps":args.rollin_warmup_steps,"precision":"FP32"}
    started=time.time()
    model.train()
    last_val=None
    for step in range(1,args.steps+1):
        windows=sample_windows(train,args.batch_size,config.context_bytes,torch.device("cpu"))
        cap=max(1,math.ceil(args.max_rollin_steps*min(1.0,step/args.rollin_warmup_steps)))
        rollin=int(torch.randint(1,cap+1,()).item())
        model.zero_grad(set_to_none=True)
        teacher,_=model.training_loss(windows)
        rolled=build_on_policy_context(model,windows,rollin_steps=rollin,temperature=1.0,top_k=32)
        on_policy=F.cross_entropy(differentiable_next_byte_logits(model,rolled),windows[:,-1].long())
        total=teacher+args.on_policy_weight*on_policy
        if not bool(torch.isfinite(total)):
            raise FloatingPointError(f"Non-finite objective at step {step}")
        total.backward()
        progress=step/args.steps
        lr=args.learning_rate*min(1.0,step/100.0)*(0.25+0.75*math.sqrt(max(0.0,1.0-progress)))
        grad_norm=flow.step(model,lr)
        bytes_seen+=args.batch_size*config.context_bytes
        if step==1 or step%50==0:
            print(f"step={step}/{args.steps} teacher={float(teacher.detach()):.4f} on_policy={float(on_policy.detach()):.4f} total={float(total.detach()):.4f} rollin={rollin} grad={grad_norm:.4f} lr={lr:.6f} elapsed={time.time()-started:.1f}s",flush=True)
        if step%args.eval_interval==0 or step==args.steps:
            last_val=evaluate(model,validation,**eval_args)
            history.append({"step":step,**last_val})
            print(f"validation step={step} teacher={last_val['teacher_forcing_ce']:.5f} on_policy={last_val['on_policy_ce']:.5f} composite={last_val['composite']:.5f}",flush=True)
            vh=normalize_validation_history([{"step":row["step"],"ru":row["teacher_forcing_ce"],"mean":row["teacher_forcing_ce"]} for row in history],languages=("ru",))
            metadata={"kind":"small_corpus_trainability_experiment","variant":"center_shared_signal_v1","training_method":train_cfg["training_method"],"dataset_metadata_sha256":manifest_sha,"source_git_blob_sha1":SOURCE_BLOB_SHA1,"test_split_accessed":False}
            checkpoint_dir.mkdir(parents=True,exist_ok=True)
            args_ck={"bytes_seen":bytes_seen,"config":{"training":train_cfg},"dataset_metadata_sha256":manifest_sha,"dataset_split_hashes":{"ru":{"train":train_info["sha256"],"validation":val_info["sha256"]}},"optimizer_config":optim_cfg,"device":torch.device("cpu"),"validation_history":vh,"candidate_metadata":metadata}
            if last_val["composite"]<best_composite:
                best_composite=last_val["composite"]
                best_step=step
                best_teacher=last_val["teacher_forcing_ce"]
                metadata["best_composite_validation_loss"]=best_composite
                metadata["best_composite_step"]=best_step
                save_checkpoint(checkpoint_dir/"best.rfs2",model,step=step,best_validation_loss=best_teacher,**args_ck)
            if step==args.steps:
                save_checkpoint(checkpoint_dir/"latest.rfs2",model,step=step,best_validation_loss=best_teacher,**args_ck)

    final_generation=generation_probes(model,prompts,args.seed+6000,args.max_new_bytes)
    checkpoint=checkpoint_dir/"latest.rfs2"
    with RFS2Reader(checkpoint) as reader:
        reader.verify_all()
    restored,restored_meta,_=load_fractal_rfs2(checkpoint,device=torch.device("cpu"))
    for name,tensor in model.state_dict().items():
        if not torch.equal(tensor,restored.state_dict()[name]):
            raise RuntimeError(f"RFS2 exact round-trip failed for {name}")
    if int(restored_meta.get("training_state",{}).get("step",-1))!=args.steps:
        raise RuntimeError("RFS2 checkpoint reports wrong step")

    report={
        "experiment":"HEL Fractal 0.2 small-corpus mixed teacher-forcing/on-policy probe",
        "model":model.config_dict(),"parameter_count":model.parameter_count(),"training_config":train_cfg,
        "source":dataset_meta["source"],
        "dataset":{"manifest_sha256":manifest_sha,"train_bytes":len(train),"validation_bytes":len(validation),"train_sha256":train_info["sha256"],"validation_sha256":val_info["sha256"],"split_policy":"one-document contiguous 82/18 split at paragraph boundary","test_split_created_or_accessed":False},
        "initial_validation":initial,"validation_history":history,"final_validation":last_val,
        "best_composite_validation":{"loss":best_composite,"step":best_step},
        "initial_generation":initial_generation,"final_generation":final_generation,
        "checkpoint":{"path":str(checkpoint),"bytes":checkpoint.stat().st_size,"sha256":sha256_file(checkpoint),"official_RFS2Reader_verify_all":"passed","official_RFS2Writer_loader_exact_tensor_roundtrip":"passed"},
        "elapsed_seconds":time.time()-started,"test_split_accessed":False,
        "limitations":["Single short document; validation is a held-out contiguous tail from the same work.","This tests trainability and generation mechanics, not broad Russian language competence.","CPU execution only; no GTX 1650 throughput claim."]
    }
    (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    main()
