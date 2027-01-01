#!/usr/bin/env python3
"""Deterministic CPU benchmark: RFS2 container, RFSRF2 exact graph, zlib, Safetensors."""
from __future__ import annotations
import argparse, json, os, platform, statistics, struct, sys, tempfile, time, zlib
from collections import Counter
from pathlib import Path
from typing import Any
import numpy as np

# Direct script execution places this directory, not the repository root, on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rfs2 import RFS2Reader, RFS2Writer, RFSRF2Reader, RFSRF2Writer
from rfs2.fractal_discovery import DiscoveryConfig

MIB = 1024 * 1024
CHUNK = 256 * 1024
MAGIC = b"R2ZREF01"


def make_cases(size_mib: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(20270101)
    side = 1024
    fp32 = rng.standard_normal((side, side), dtype=np.float32)
    fp16 = rng.standard_normal((side, side), dtype=np.float32).astype(np.float16)
    sparse = np.zeros((side, side), dtype=np.float32)
    mask = rng.random((side, side)) < 0.02
    sparse[mask] = rng.standard_normal(int(mask.sum()), dtype=np.float32)
    repeated = np.tile(rng.standard_normal((256, 256), dtype=np.float32), (4, 4))
    identical = rng.standard_normal((side, side), dtype=np.float32)
    near = rng.standard_normal((side, side), dtype=np.float32)
    changed = near.copy()
    changed[:16, :] += np.float32(0.001)
    target = size_mib * MIB
    line = ("2027-01-01T12:00:00Z INFO worker=encoder shard=07 event=chunk_written "
            "codec=deflate bytes=262144 status=ok\n").encode("ascii")
    logs = (line * ((target + len(line) - 1) // len(line)))[:target]
    records = [
        {"step": i, "layer": i % 48, "tensor": f"layer_{i % 48}.weight",
         "bytes": (i * 4099) % 1048576, "loss": round((i % 997) / 997.0, 7),
         "status": "written" if i % 7 else "deduplicated"}
        for i in range(max(1, target // 100))
    ]
    json_data = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    random_binary = rng.integers(0, 256, size=target, dtype=np.uint8)
    as_u8 = lambda data: np.frombuffer(data, dtype=np.uint8).copy()
    return [
        {"name":"weights_fp32_random","category":"weights","description":"Gaussian FP32, 4 MiB.",
         "tensors":[("weights",fp32)],"rfsrf2":False},
        {"name":"weights_fp16_random","category":"weights","description":"Gaussian FP16, 2 MiB.",
         "tensors":[("weights",fp16)],"rfsrf2":False},
        {"name":"weights_fp32_sparse","category":"weights","description":"Dense FP32 with 98% exact zeros.",
         "tensors":[("weights",sparse)],"rfsrf2":False},
        {"name":"weights_repeated_blocks","category":"weights","description":"FP32 matrix tiled from a repeated random 256x256 block.",
         "tensors":[("weights",repeated)],"rfsrf2":False},
        {"name":"weights_identical_checkpoint_pair","category":"weights/checkpoints","description":"Two identical FP32 1024x1024 checkpoints.",
         "tensors":[("base",identical),("target",identical.copy())],"rfsrf2":True},
        {"name":"weights_near_checkpoint_pair","category":"weights/checkpoints","description":"Two FP32 checkpoints; 16 of 1024 rows changed in target.",
         "tensors":[("base",near),("target",changed)],"rfsrf2":True},
        {"name":"other_text_logs","category":"other/text","description":"Repeated structured log lines.",
         "tensors":[("payload",as_u8(logs))],"rfsrf2":False},
        {"name":"other_json_records","category":"other/structured","description":"Deterministic JSON records as UTF-8 bytes.",
         "tensors":[("payload",as_u8(json_data))],"rfsrf2":False},
        {"name":"other_random_binary","category":"other/binary","description":"High-entropy binary payload.",
         "tensors":[("payload",random_binary)],"rfsrf2":False},
    ]


def dtype_name(a: np.ndarray) -> str:
    table = {("f",2):"F16",("f",4):"F32",("f",8):"F64",
             ("i",1):"I8",("i",2):"I16",("i",4):"I32",("i",8):"I64",
             ("u",1):"U8",("u",2):"U16",("u",4):"U32",("u",8):"U64",("b",1):"BOOL"}
    try: return table[(a.dtype.kind,a.dtype.itemsize)]
    except KeyError as e: raise TypeError(f"Unsupported dtype {a.dtype}") from e


def raw_rows(case):
    return [(n,np.ascontiguousarray(a),np.ascontiguousarray(a).tobytes()) for n,a in case["tensors"]]


def summarize(raw_bytes, trials):
    w = statistics.median(x["write_seconds"] for x in trials)
    r = statistics.median(x["read_seconds"] for x in trials)
    size = int(trials[-1]["file_bytes"])
    footer_times=[x["footer_verify_seconds"] for x in trials if "footer_verify_seconds" in x]
    return {"file_bytes":size,"write_seconds_median":round(w,6),"read_seconds_median":round(r,6),
            "footer_verify_seconds_median":round(statistics.median(footer_times),6) if footer_times else None,
            "write_mib_s":round(raw_bytes/MIB/max(w,1e-12),2),
            "read_mib_s":round(raw_bytes/MIB/max(r,1e-12),2),
            "raw_to_file_ratio":round(raw_bytes/max(size,1),4),
            "file_size_change_pct":round((size/raw_bytes-1)*100,2),"trials":trials}


def run_zlib(rows, folder, name, repeats):
    raw_bytes=sum(len(raw) for _,_,raw in rows); trials=[]
    for _ in range(repeats):
        path=folder/f"{name}.zlibset"; start=time.perf_counter()
        packed=[(raw,zlib.compress(raw,6)) for _,_,raw in rows]
        with path.open("wb") as f:
            f.write(MAGIC); f.write(struct.pack("<I",len(packed)))
            for raw,comp in packed: f.write(struct.pack("<QQ",len(raw),len(comp))); f.write(comp)
            f.flush(); os.fsync(f.fileno())
        write_s=time.perf_counter()-start
        start=time.perf_counter()
        with path.open("rb") as f:
            if f.read(len(MAGIC))!=MAGIC: raise RuntimeError("zlib framing mismatch")
            count=struct.unpack("<I",f.read(4))[0]
            if count!=len(rows): raise RuntimeError("zlib tensor count mismatch")
            for name0,_,expected in rows:
                raw_size,comp_size=struct.unpack("<QQ",f.read(16))
                restored=zlib.decompress(f.read(comp_size))
                if raw_size!=len(expected) or restored!=expected: raise RuntimeError(f"zlib mismatch: {name0}")
            if f.read(1): raise RuntimeError("zlib trailing bytes")
        read_s=time.perf_counter()-start
        trials.append({"write_seconds":write_s,"read_seconds":read_s,"file_bytes":path.stat().st_size})
        path.unlink()
    return summarize(raw_bytes,trials)


def run_safetensors(rows, folder, name, repeats):
    from safetensors.numpy import save_file, load_file
    raw_bytes=sum(len(raw) for _,_,raw in rows); trials=[]
    for _ in range(repeats):
        path=folder/f"{name}.safetensors"; start=time.perf_counter()
        save_file({n:a for n,a,_ in rows},str(path)); write_s=time.perf_counter()-start
        start=time.perf_counter(); loaded=load_file(str(path))
        for n,_,expected in rows:
            if np.ascontiguousarray(loaded[n]).tobytes()!=expected: raise RuntimeError(f"Safetensors mismatch: {n}")
        read_s=time.perf_counter()-start
        trials.append({"write_seconds":write_s,"read_seconds":read_s,"file_bytes":path.stat().st_size})
        path.unlink()
    return summarize(raw_bytes,trials)


def run_rfs2(rows, folder, name, codec, paged, repeats):
    raw_bytes=sum(len(raw) for _,_,raw in rows); trials=[]
    for _ in range(repeats):
        path=folder/f"{name}.rfs2"; start=time.perf_counter()
        with RFS2Writer(path,max_chunk_bytes=CHUNK,deflate_level=6,paged_index=paged) as writer:
            for n,a,_ in rows:
                writer.add_tensor(n,a.tobytes(),dtype=dtype_name(a),shape=a.shape,codec=codec)
            writer.finalize()
        write_s=time.perf_counter()-start
        start=time.perf_counter()
        with RFS2Reader(path) as reader:
            if set(reader.tensors)!={n for n,_,_ in rows}: raise RuntimeError("RFS2 tensor inventory mismatch")
            for n,_,expected in rows:
                if reader.read_tensor(n)!=expected: raise RuntimeError(f"RFS2 mismatch: {n}")
            read_s=time.perf_counter()-start
            footer_start=time.perf_counter()
            if not reader.verify_integrity(): raise RuntimeError("RFS2 footer integrity failure")
            footer_verify_s=time.perf_counter()-footer_start
            ids={cid for t in reader.tensors.values() for cid in t["chunks"]}
            codecs=Counter(reader.chunks[cid]["codec"] for cid in ids)
            data_bytes=int(reader.header["data_size"]); chunk_count=len(reader.chunks)
        trials.append({"write_seconds":write_s,"read_seconds":read_s,"footer_verify_seconds":footer_verify_s,
                       "file_bytes":path.stat().st_size,"data_bytes":data_bytes,"chunk_count":chunk_count,
                       "unique_referenced_chunks":len(ids),"codec_counts":dict(sorted(codecs.items()))})
        path.unlink()
    result=summarize(raw_bytes,trials)
    result.update({"data_bytes":trials[-1]["data_bytes"],"chunk_count":trials[-1]["chunk_count"],
                   "unique_referenced_chunks":trials[-1]["unique_referenced_chunks"],
                   "codec_counts":trials[-1]["codec_counts"],
                   "raw_to_payload_ratio":round(raw_bytes/max(trials[-1]["data_bytes"],1),4)})
    return result


def run_rfsrf2(rows, folder, name, repeats):
    raw_bytes=sum(len(raw) for _,_,raw in rows); trials=[]; build=None
    for _ in range(repeats):
        path=folder/f"{name}.rfsrf"
        cfg=DiscoveryConfig(max_blocks=64,max_block_bytes=CHUNK,max_total_input_bytes=64*MIB,
            max_approximate_block_bytes=CHUNK,max_candidates_per_target=8,max_total_candidates=1024,
            max_bucket_entries_per_target=512,max_index_entries=8192,max_pair_evaluations=4096,
            max_pair_raw_bytes=128*MIB,allow_approximate=False,include_non_saving=True,
            cross_group_search=True,compression_level=6)
        start=time.perf_counter()
        with RFSRF2Writer(path,version="v1",object_id="rfs2-efficiency-benchmark",
                          leaf_bytes=CHUNK,deflate_level=6,discovery_config=cfg) as writer:
            for n,a,_ in rows:
                if a.shape!=(1024,1024) or a.dtype!=np.dtype("float32"):
                    raise ValueError("RFSRF2 test requires 1024x1024 FP32 pairs")
                writer.add_tensor(n,a,block_shape=(256,256))
            build=writer.finalize()
        write_s=time.perf_counter()-start
        start=time.perf_counter()
        with RFSRF2Reader(path,verify_footer=False,cache_bytes=2*MIB) as reader:
            for n,a,_ in rows:
                restored=reader.read_tensor("v1",n)
                if not np.array_equal(restored,a): raise RuntimeError(f"RFSRF2 mismatch: {n}")
            read_s=time.perf_counter()-start
            footer_start=time.perf_counter()
            reader.verify_footer()
            footer_verify_s=time.perf_counter()-footer_start
        trials.append({"write_seconds":write_s,"read_seconds":read_s,
                       "footer_verify_seconds":footer_verify_s,"file_bytes":path.stat().st_size})
        path.unlink()
    result=summarize(raw_bytes,trials)
    keys=("payload_bytes","manifest_bytes","container_overhead_bytes","leaf_node_count","split_node_count",
          "ref_node_count","selected_domain_ref_count","zero_residual_domain_ref_count",
          "exact_residual_domain_ref_count","standalone_block_count","discovery_candidate_count",
          "encoder_candidate_cost_probe_count")
    result["graph_stats"]={k:build.get(k) for k in keys}
    result["payload_bytes"]=int(build["payload_bytes"])
    result["raw_to_payload_ratio"]=round(raw_bytes/max(int(build["payload_bytes"]),1),4)
    return result


def cpu_model():
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"): return line.split(":",1)[1].strip()
        except OSError: pass
    return platform.processor() or "unknown"


def markdown(report):
    fmt=lambda x: "—" if not x else f'{x["raw_to_file_ratio"]:.2f}×'
    speed=lambda x: "—" if not x else f'{x["write_mib_s"]:.1f}/{x["read_mib_s"]:.1f}'
    lines=["# RFS2 — измерение сжатия и скорости","",
      f'- UTC: {report["environment"]["timestamp_utc"]}',
      f'- Commit: {report["environment"]["github_sha"]}',
      f'- CPU: {report["environment"]["cpu_model"]}',
      f'- Python {report["environment"]["python"]}; NumPy {report["environment"]["numpy"]}; repeats={report["parameters"]["repeats"]}',
      "",
      "Синтетические детерминированные данные, CPU-only, lossless. Архивный размер включает метаданные, индексы и контрольные суммы. Скорости MiB/s: W=запись с finalize/fsync, R=полное чтение с проверкой.",
      "",
      "| Набор | Логический объём | zlib 6 | Safetensors | RFS2 v2 RAW | RFS2 v2 auto | RFS2 v2.1 auto |",
      "|---|---:|---:|---:|---:|---:|---:|"]
    for c in report["cases"]:
        m=c["methods"]
        lines.append(f'| {c["name"]} | {c["logical_bytes"]/MIB:.2f} MiB | {fmt(m.get("zlib6"))} | {fmt(m.get("safetensors"))} | {fmt(m.get("rfs2_v20_raw"))} | {fmt(m.get("rfs2_v20_auto"))} | {fmt(m.get("rfs2_v21_auto"))} |')
    lines += ["","| Набор | zlib W/R | RFS2 RAW W/R | RFS2 auto W/R | RFS2 2.1 auto W/R |",
      "|---|---:|---:|---:|---:|"]
    for c in report["cases"]:
        m=c["methods"]
        lines.append(f'| {c["name"]} | {speed(m.get("zlib6"))} | {speed(m.get("rfs2_v20_raw"))} | {speed(m.get("rfs2_v20_auto"))} | {speed(m.get("rfs2_v21_auto"))} |')
    lines += ["","## RFSRF2: точные межтензорные ссылки и остатки","",
      "| Сценарий | Логический объём | Файл | Экономия | W | R | DOMAIN_REF | REF | Residual |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in report["cases"]:
        v=c.get("rfsrf2")
        if not v: continue
        g=v["graph_stats"]; savings=(1-v["file_bytes"]/c["logical_bytes"])*100
        lines.append(f'| {c["name"]} | {c["logical_bytes"]/MIB:.2f} MiB | {v["file_bytes"]/MIB:.2f} MiB | {savings:.1f}% | {v["write_mib_s"]:.1f} | {v["read_mib_s"]:.1f} | {g.get("selected_domain_ref_count",0)} | {g.get("ref_node_count",0)} | {g.get("exact_residual_domain_ref_count",0)} |')
    lines += ["","## Как читать результаты","",
      "- raw_to_file_ratio = логические исходные байты / полный размер готового файла. Выше 1× — экономия; ниже 1× — накладные расходы.",
      "- raw_to_payload_ratio исключает манифест/индекс и показывает только полезную область хранения.",
      "- zlib 6 — независимое сжатие каждого тензора; Safetensors — контрольный несжатый форматный baseline.",
      "- RFS2 read MiB/s включает open и точное чтение/декодирование тензоров; полная SHA-256 проверка footer измеряется отдельно в footer_verify_seconds_median.",
      "- RFSRF2 проходит только при точном восстановлении массивов FP32; это не lossy-тест.",
      "- Тесты синтетические и не заменяют измерение на настоящих checkpoint-файлах.",
      "- RFSRF3 исключён из lossless-таблицы: текущий физический payload RFSRF3 хранится RAW; controlled-loss оценка требует отдельной проверки качества/ошибки.",""]
    return "\n".join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",default="rfs2-benchmark-results")
    p.add_argument("--size-mib",type=int,default=4)
    p.add_argument("--repeats",type=int,default=2)
    a=p.parse_args()
    if not 1<=a.size_mib<=32: p.error("--size-mib must be in [1,32]")
    if not 1<=a.repeats<=5: p.error("--repeats must be in [1,5]")
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    report={"schema":"RFS2-EFFICIENCY-BENCHMARK-V1",
      "environment":{"timestamp_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
       "github_sha":os.environ.get("GITHUB_SHA","local"),"runner_os":platform.platform(),
       "cpu_model":cpu_model(),"cpu_count":os.cpu_count(),"python":platform.python_version(),"numpy":np.__version__},
      "parameters":{"seed":20270101,"size_mib":a.size_mib,"repeats":a.repeats,
       "chunk_bytes":CHUNK,"rfsrf2_block_shape":[256,256],"lossless_only":True},"cases":[]}
    with tempfile.TemporaryDirectory(prefix="rfs2-efficiency-",dir=str(out)) as temp:
        folder=Path(temp)
        for case in make_cases(a.size_mib):
            rows=raw_rows(case); logical=sum(len(raw) for _,_,raw in rows); methods={}
            methods["zlib6"]=run_zlib(rows,folder,case["name"],a.repeats)
            methods["safetensors"]=run_safetensors(rows,folder,case["name"],a.repeats)
            methods["rfs2_v20_raw"]=run_rfs2(rows,folder,case["name"],"raw",False,a.repeats)
            methods["rfs2_v20_auto"]=run_rfs2(rows,folder,case["name"],"auto",False,a.repeats)
            methods["rfs2_v21_auto"]=run_rfs2(rows,folder,case["name"],"auto",True,a.repeats)
            graph=run_rfsrf2(rows,folder,case["name"],a.repeats) if case["rfsrf2"] else None
            report["cases"].append({"name":case["name"],"category":case["category"],
              "description":case["description"],"logical_bytes":logical,"tensor_count":len(rows),
              "methods":methods,"rfsrf2":graph})
            print(f'{case["name"]}: RAW={methods["rfs2_v20_raw"]["raw_to_file_ratio"]:.2f}x '
                  f'auto={methods["rfs2_v20_auto"]["raw_to_file_ratio"]:.2f}x '
                  f'zlib={methods["zlib6"]["raw_to_file_ratio"]:.2f}x',flush=True)
    (out/"rfs2_efficiency_results.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,sort_keys=True)+"\n",encoding="utf-8")
    md=markdown(report); (out/"rfs2_efficiency_results.md").write_text(md,encoding="utf-8")
    print(md)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
