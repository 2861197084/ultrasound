"""PIPs++ 官方模型的 EchoXFlow 全轨迹微调、完整评测与效率测量入口。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shlex
import shutil
import sys
import time

import numpy as np
import torch

from echoxflow_data import ROOT, TrainingDataset, load_manifest, load_sequence, prepare, save_json, save_npz, sha_file
from cycle_metrics import aggregate_videos, aggregate_with_ci, error_metrics, score_record
from nets.pips2 import Pips


def initialize(config):
    torch.set_num_threads(config["torch_threads"])
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)


def make_model(checkpoint):
    model = Pips(stride=8).cuda()
    data = torch.load(checkpoint,map_location="cpu",weights_only=False)
    state = data["model_state_dict"]
    model.load_state_dict(state,strict=True)
    model.checkpoint_info = dict(path=str(Path(checkpoint).resolve()),sha256=sha_file(checkpoint))
    return model


@torch.inference_mode()
def infer(model, frames, query, config):
    """CPU 原生灰度 uint8 输入到 CPU 像素轨迹；所有图像帧一次联合推理。"""
    video = torch.as_tensor(np.ascontiguousarray(frames),device="cuda").float()[None,:,None].repeat(1,1,3,1,1)
    query = torch.as_tensor(np.ascontiguousarray(query),device="cuda").float()
    output = []
    for start in range(0,len(query),config["eval_point_chunk"]):
        init = query[None,None,start:start+config["eval_point_chunk"]].repeat(1,len(frames),1,1)
        prediction,_,_,_ = model(init,video,iters=config["eval_iters"])
        output.append(prediction[-1][0].cpu().numpy())
    result = np.concatenate(output,axis=1)
    if not np.isfinite(result).all() or not np.allclose(result[0],query.cpu().numpy(),atol=1e-5,rtol=0):
        raise FloatingPointError("Invalid prediction or moved ED query")
    return result


def query_indices(sample, middle=False):
    selected = sample["valid"][0] & sample["valid"][1:].any(0)
    if middle:
        layer = sample.get("wall_layer",sample["point_indices"]%5)
        selected &= layer==2
    return np.flatnonzero(selected)


@torch.inference_mode()
def validation(model, records, config):
    model.eval()
    rows = []
    for record in records:
        sample = load_sequence(record,config)
        selected = query_indices(sample,middle=True)
        prediction = infer(model,sample["frames"],sample["trajs"][0,selected],config)
        scale = record["grid"]["side_m"] * 1000 / (config["image_size"]-1)
        origin = np.asarray(record["grid"]["origin_m"])*1000
        valid = sample["valid"][:,selected].copy()
        valid[0] = False
        metric = error_metrics(prediction*scale+origin,sample["points_m"][:,selected]*1000,
            valid,record["grid"]["side_m"]*1000)
        rows.append(dict(id=record["id"],exam_id=record["exam_id"],strata={"whole/midwall":metric}))
    return aggregate_videos(rows)


@torch.inference_mode()
def evaluate(model, records, config, destination):
    model.eval()
    destination = Path(destination)
    rows = []
    began = time.monotonic()
    for number,record in enumerate(sorted(records,key=lambda r:r["id"]),1):
        sample = load_sequence(record,config)
        selected = query_indices(sample)
        middle = sample["point_indices"][selected]%5==2
        tracks = infer(model,sample["frames"],sample["trajs"][0,selected],config)
        main = infer(model,sample["frames"],sample["trajs"][0,selected[middle]],config)
        rows.append(score_record(record,sample,tracks,main,selected))
        save_npz(destination/"predictions"/(record["id"]+".npz"),tracks=tracks,main_tracks=main,
            point_indices=selected,main_point_indices=selected[middle],
            frame_indices=sample["frame_indices"],timestamps=sample["timestamps"],query_frame=np.int64(0))
        if number%10==0 or number==len(records):
            print(json.dumps(dict(evaluation=destination.name,videos=number,total=len(records))),flush=True)
    result = aggregate_with_ci(rows)
    result.update(status="complete",split=records[0]["split"],evaluation_seconds=time.monotonic()-began,
        checkpoint=model.checkpoint_info,
        protocol=dict(query="ED1 ground truth, excluded",aggregation="video then examination equal weight",
            scale="physical square side maps to 256",delta="strict <",sdr="<=",
            mte="per-point time median, then point mean",common_unlabelled="exclude five anchors",
            q4="per-video valid middle-wall GT displacement >= 75th percentile",
            inference=f"middle-wall-only primary; independent all-five-layers diagnostic; native {config['eval_iters']} iterations"))
    save_json(destination/"metrics.json",result)
    return result


@torch.inference_mode()
def evaluate_synthetic(model, config, destination, variant):
    from synthetic_camus import SyntheticCAMUSDataset
    model.eval()
    dataset = SyntheticCAMUSDataset(ROOT/"../data/synthetic_camus",variant,config["image_size"])
    destination = Path(destination)
    rows,preprocessing = [],[]
    began = time.monotonic()
    for number,source in enumerate(dataset,1):
        transform = source["pixel_to_mm"]
        size = source["images"].shape[-1]
        sample = dict(frames=source["images"][:,0],trajs=source["points_px"],points_m=source["points_mm"]/1000,
            valid=source["in_sector"],point_indices=np.arange(len(source["wall_layer"])),wall_layer=source["wall_layer"],
            timestamps=source["timestamps"],frame_indices=np.arange(len(source["images"])),contour_indices=np.arange(len(source["images"])))
        record = dict(id=source["id"],exam_id=source["exam_id"],es_index=source["es_index"],
            grid=dict(side_m=float(transform[0,0]*(size-1)/1000),origin_m=(transform[:2,2]/1000).tolist()))
        selected = query_indices(sample)
        middle = sample["wall_layer"][selected]==2
        tracks = infer(model,sample["frames"],sample["trajs"][0,selected],config)
        main = infer(model,sample["frames"],sample["trajs"][0,selected[middle]],config)
        rows.append(score_record(record,sample,tracks,main,selected,external=True))
        preprocessing.append(dict(id=source["id"],**source["preprocessing"]))
        save_npz(destination/"predictions"/(source["id"]+".npz"),tracks=tracks,main_tracks=main,
            point_indices=selected,main_point_indices=selected[middle],timestamps=source["timestamps"],
            pixel_to_mm=transform,query_frame=np.int64(0))
        if number%10==0 or number==len(dataset):
            print(json.dumps(dict(external=variant,videos=number,total=len(dataset))),flush=True)
    result = aggregate_with_ci(rows)
    result.update(status="complete",dataset="Synthetic CAMUS",variant=variant,preprocessing=preprocessing,
        checkpoint=model.checkpoint_info,
        time_basis="normalized provided sequence, no measured FPS or ED2 field",external_test=True,
        evaluation_seconds=time.monotonic()-began)
    save_json(destination/"metrics.json",result)
    return result


@torch.inference_mode()
def benchmark(model, records, config, destination):
    model.eval()
    gc.collect()
    torch.cuda.empty_cache()
    records = sorted(records,key=lambda r:r["id"])
    def inputs(record):
        sample = load_sequence(record,config)
        selected = query_indices(sample,middle=True)
        return sample["frames"],sample["trajs"][0,selected]
    for record in records[:3]:
        infer(model,*inputs(record),config)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rows = {r["id"]:dict(id=r["id"],exam_id=r["exam_id"],seconds=[]) for r in records}
    for repeat in range(3):
        for record in records:
            frames,query = inputs(record)
            torch.cuda.synchronize()
            started = time.perf_counter()
            infer(model,frames,query,config)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-started
            rows[record["id"]]["seconds"].append(elapsed)
            rows[record["id"]].update(frames=len(frames),query_points=len(query))
        print(json.dumps(dict(benchmark=records[0]["split"],repeat=repeat+1)),flush=True)
    rows = list(rows.values())
    for row in rows:
        row["mean_seconds"] = float(np.mean(row["seconds"]))
    result = dict(status="complete",videos=rows,split=records[0]["split"],repeats=3,batch_size=1,
        checkpoint=model.checkpoint_info,
        warmup_ids=[r["id"] for r in records[:3]],precision="FP32",resolution=config["image_size"],
        inference_iterations=config["eval_iters"],query_context="middle-wall-only",
        timing="CPU native uint8 images/query to CPU trajectory, including transfers/feature extraction/tracking; excluding disk/metrics",
        ait_seconds=float(np.mean([r["mean_seconds"] for r in rows])),
        milliseconds_per_frame=1000*sum(r["mean_seconds"] for r in rows)/sum(r["frames"] for r in rows),
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        gpu=torch.cuda.get_device_name(),gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),torch_version=torch.__version__)
    save_json(Path(destination)/"benchmark.json",result)
    return result


def provenance(config, manifest, destination):
    destination.mkdir(parents=True,exist_ok=True)
    files = [Path("baseline.py"),Path("echoxflow_data.py"),Path("cycle_metrics.py"),Path("synthetic_camus.py"),Path("echoxflow_cycle3_protocol.json")]
    files += [p.relative_to(ROOT) for folder in ("nets","utils") for p in (ROOT/folder).glob("*.py")]
    hashes = {}
    for path in files:
        target = destination/"source"/path
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/path,target)
        hashes[str(path)] = sha_file(ROOT/path)
    props = torch.cuda.get_device_properties(0)
    runtime = dict(created_utc=datetime.now(timezone.utc).isoformat(),command=shlex.join([sys.executable,"-B",*sys.argv]),
        working_directory=str(ROOT),pid=os.getpid(),config=config,source_sha256=hashes,
        initialization=dict(path=config["checkpoint"],sha256=sha_file(ROOT/config["checkpoint"]),
            source="https://github.com/aharley/pips2",upstream_revision=config["upstream_revision"],dataset="PointOdyssey"),
        manifest_sha256=sha_file(ROOT/config["prepared"]/"manifest.json"),cohort=manifest["counts"],
        examinations=manifest["examinations"],python=sys.version,packages={d.metadata["Name"]:d.version for d in importlib.metadata.distributions()},
        gpu=dict(name=props.name,uuid=str(props.uuid),memory_bytes=props.total_memory),
        precision="FP32",parameters=17565410,
        cuda_backend=dict(cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_benchmark=torch.backends.cudnn.benchmark),
        supervision="all five layers, all available valid times in sampled native 36-frame clips")
    save_json(destination/"runtime.json",runtime)
    save_json(destination/"config.json",config)


def save_checkpoint(path, model, optimizer, scheduler, epoch, updates, best, config):
    value = dict(model_state_dict=model.state_dict(),epoch=epoch,updates=updates,best_epe_mm=best,config=config)
    if optimizer is not None:
        value.update(optimizer_state_dict=optimizer.state_dict(),scheduler_state_dict=scheduler.state_dict(),
            torch_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state_all(),
            numpy_rng_state=np.random.get_state(),python_rng_state=random.getstate())
    temporary = Path(str(path)+".part")
    torch.save(value,temporary)
    temporary.replace(path)


def native_training_loss(model, batch, config):
    video = batch["rgbs"].cuda(non_blocking=True)
    truth = batch["trajs"].cuda(non_blocking=True)
    valid = batch["valid"].cuda(non_blocking=True)
    # 与官方 train.run_model 一致的随机初始化混合和转置增强。
    if np.random.rand()<.5:
        video = video.transpose(-1,-2)
        truth = truth.flip([-1])
    b,s,n,_ = truth.shape
    random_positions = torch.as_tensor(np.random.uniform(0,config["image_size"]-1,(b,s,n,2)),device="cuda",dtype=torch.float32)
    coefficient = torch.as_tensor(np.random.uniform(0,1,(b,1,n,1)),device="cuda",dtype=torch.float32)
    initial = random_positions*coefficient+truth*(1-coefficient)
    mask = torch.as_tensor(np.random.uniform(0,1,(b,1,n,1))>.5,device="cuda")
    stationary = truth[:,:1].repeat(1,s,1,1)
    initial = torch.where(mask,initial,stationary)
    initial = torch.where(valid[...,None].bool(),initial,stationary)
    initial[:,:1] = truth[:,:1]
    _,_,_,loss = model(initial,video,iters=config["train_iters"],trajs_g=truth,vis_g=valid,valids=valid,is_train=True)
    return loss


def final_evaluation(model, manifest, config, destination):
    # 固定 best 后先最终测试；后续只产生验证审计、外部测试和效率产物。
    for split in ("test","validation"):
        records = [r for r in manifest["records"] if r["split"]==split]
        evaluate(model,records,config,destination/split)
    for variant in ("clean","artifact"):
        evaluate_synthetic(model,config,destination/f"synthetic_{variant}",variant)
    for split in ("test","validation"):
        benchmark(model,[r for r in manifest["records"] if r["split"]==split],config,destination/split)


def train(config, manifest, destination, resume=False):
    initialize(config)
    train_records = [r for r in manifest["records"] if r["split"]=="train"]
    val_records = [r for r in manifest["records"] if r["split"]=="validation"]
    destination.mkdir(parents=True,exist_ok=True)
    checkpoint = destination/"last.pt" if resume else ROOT/config["checkpoint"]
    model = make_model(checkpoint)
    dataset = TrainingDataset(train_records,config)
    optimizer = torch.optim.AdamW(model.parameters(),lr=config["learning_rate"],weight_decay=config["weight_decay"],eps=1e-8)
    steps_per_epoch = math.ceil(len(dataset)/config["accumulation_steps"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer,config["learning_rate"],
        total_steps=steps_per_epoch*config["epochs"]+100,pct_start=.1,cycle_momentum=False,anneal_strategy="linear")
    first_epoch,updates,best = 0,0,math.inf
    if resume:
        saved = torch.load(checkpoint,map_location="cpu",weights_only=False)
        if saved["config"] != config:
            raise ValueError("Resume configuration differs from checkpoint")
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        torch.set_rng_state(saved["torch_rng_state"])
        torch.cuda.set_rng_state_all(saved["cuda_rng_state"])
        np.random.set_state(saved["numpy_rng_state"])
        random.setstate(saved["python_rng_state"])
        first_epoch,updates,best = saved["epoch"],saved["updates"],saved["best_epe_mm"]
    else:
        if (destination/"last.pt").exists():
            raise FileExistsError("Existing run requires --resume")
        provenance(config,manifest,destination)
        initial = validation(model,val_records,config)
        best = initial["summary"]["whole/midwall"]["epe_mm"]
        save_json(destination/"initial_validation.json",initial)
        save_checkpoint(destination/"best.pt",model,None,None,0,0,best,config)
        print(json.dumps(dict(epoch=0,validation_epe_mm=best)),flush=True)
    began = time.monotonic()
    history_path = destination/"history.jsonl"
    for epoch in range(first_epoch,config["epochs"]):
        dataset.epoch = epoch
        generator = torch.Generator().manual_seed(epoch)
        loader = torch.utils.data.DataLoader(dataset,batch_size=1,shuffle=True,generator=generator,
            num_workers=config["loader_workers"],pin_memory=True)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        for index,batch in enumerate(loader):
            group_start = index//config["accumulation_steps"]*config["accumulation_steps"]
            group_size = min(config["accumulation_steps"],len(loader)-group_start)
            loss = native_training_loss(model,batch,config)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch+1}, video {batch['id']}")
            (loss/group_size).backward()
            losses.append(float(loss.detach()))
            if (index+1)%config["accumulation_steps"]==0 or index+1==len(loader):
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(),config["grad_clip"])
                if not torch.isfinite(norm):
                    raise FloatingPointError("Nonfinite training gradients")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                updates += 1
            if (index+1)%40==0:
                print(json.dumps(dict(epoch=epoch+1,videos=index+1,total=len(loader),loss=float(np.mean(losses)),updates=updates)),flush=True)
        torch.cuda.synchronize()
        train_seconds = time.monotonic()-started
        peak = torch.cuda.max_memory_allocated()/2**30
        reserved = torch.cuda.max_memory_reserved()/2**30
        metrics = validation(model,val_records,config)
        epe = metrics["summary"]["whole/midwall"]["epe_mm"]
        improved = epe<best
        if improved:
            best = epe
            save_checkpoint(destination/"best.pt",model,None,None,epoch+1,updates,best,config)
            save_json(destination/"best_validation.json",metrics)
        save_checkpoint(destination/"last.pt",model,optimizer,scheduler,epoch+1,updates,best,config)
        row = dict(epoch=epoch+1,updates=updates,train_loss=float(np.mean(losses)),validation_epe_mm=epe,
            best_epe_mm=best,is_best=improved,learning_rate=optimizer.param_groups[0]["lr"],
            train_seconds=train_seconds,epoch_seconds=time.monotonic()-started,
            train_peak_allocated_gib=peak,train_peak_reserved_gib=reserved)
        with history_path.open("a") as f:
            f.write(json.dumps(row)+"\n")
        print(json.dumps(row),flush=True)
    del optimizer,scheduler,model
    gc.collect()
    torch.cuda.empty_cache()
    model = make_model(destination/"best.pt")
    final_evaluation(model,manifest,config,destination)
    print(json.dumps(dict(status="complete",epochs=config["epochs"],updates=updates,
        best_epe_mm=best,wall_seconds=time.monotonic()-began,
        best_checkpoint_sha256=sha_file(destination/"best.pt"))),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","train","evaluate","synthetic","benchmark"))
    parser.add_argument("--config",default="echoxflow_cycle.json")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--run-dir")
    parser.add_argument("--checkpoint")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--split",choices=("validation","test"),default="test")
    parser.add_argument("--variant",choices=("clean","artifact"),default="clean")
    args = parser.parse_args()
    config = json.loads((ROOT/args.config).read_text())
    if args.seed is not None:
        config["seed"] = args.seed
    destination = ROOT/(args.run_dir or f"runs/cycle_fullsup_seed{config['seed']}")
    if args.action=="prepare":
        prepare(config)
        return
    manifest = load_manifest(config)
    if args.action=="train":
        train(config,manifest,destination,args.resume)
        return
    initialize(config)
    model = make_model(Path(args.checkpoint) if args.checkpoint else destination/"best.pt")
    records = [r for r in manifest["records"] if r["split"]==args.split]
    if args.action=="evaluate":
        evaluate(model,records,config,destination/args.split)
    elif args.action=="synthetic":
        evaluate_synthetic(model,config,destination/f"synthetic_{args.variant}",args.variant)
    else:
        benchmark(model,records,config,destination/args.split)


if __name__=="__main__":
    main()
