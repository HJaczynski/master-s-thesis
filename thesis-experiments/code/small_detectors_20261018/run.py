"""Run one prepared case; independent subprocesses preserve failures and completed work.

Requires a compute allocation. No downloads, training, final validation, or sbatch.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
import uuid
from study_common import (HERE, LEGACY, read, write, sha, identity, verify_identity,
    checkpoint, require, allocation_gate, hardware, cpu_signature, ap_gate, decision)

sys.path.extend([str(LEGACY),str(LEGACY/'conference_2026')])
PROTOCOL=read(HERE/'protocol.json')

def images(cfg,split,count):
    from PIL import Image
    if split=='development':
        data=Path(cfg['data'])
        rows=read(data/'development-manifest.json')['images'][:count]
        report=read(data/'development-images.json')
        if not report.get('complete') or len(report['images'])!=1000:
            raise ValueError('Incomplete development image report')
        records={v['id']:v for v in report['images']}
        if set(records)!={v['id'] for v in read(data/'development-manifest.json')['images']}:
            raise ValueError('Development report membership differs')
        if any(records[r['id']]['file_name']!=r['file_name'] for r in rows):
            raise ValueError('Development filenames differ between report and manifest')
        if report.get('storage',{}).get('kind')=='zip':
            from zip_images import ZipImages,validate_archives
            validate_archives(data,report)
            store=ZipImages(data,report)
            try: loaded=[store.load(r['file_name']) for r in rows]
            finally: store.close()
        else:
            loaded=[]
            for row in rows:
                path=data/'development'/row['file_name']
                if sha(path)!=records[row['id']]['sha256']:
                    raise ValueError('Development image content changed')
                with Image.open(path) as im: loaded.append(im.convert('RGB'))
    else:
        rows=read(cfg['calibration_manifest'])['images'][:count]
        records={v['id']:v for v in read(cfg['image_report'])['images']}
        loaded=[]
        for row in rows:
            path=Path(cfg['calibration_images'])/row['file_name']
            if sha(path)!=records[row['id']]['sha256']:
                raise ValueError('Calibration image changed')
            with Image.open(path) as im: loaded.append(im.convert('RGB'))
    if len(rows)!=count or any(im.size!=(row['width'],row['height']) for row,im in zip(rows,loaded)):
        raise ValueError('Decoded image count/dimensions differ')
    return rows,loaded

def stage_sequence(case):
    if case['target']=='cpu':
        stages=['export','accuracy-native-4','accuracy-fp32-4','accuracy-fp32-1','quantize','accuracy-int8-4','accuracy-int8-1']
        pairs=[(a,t) for a in ('fp32','int8') for t in (1,4)]
    else:
        stages=['export','accuracy-native-4','accuracy-onnx-4','build-fp32','accuracy-fp32-4',
                'build-fp16','accuracy-fp16-4']
        pairs=[('fp32',4),('fp16',4)]
        if case['size']==640:
            stages+=['quantize','build-int8','accuracy-int8-4']
            pairs.append(('int8',4))
    for r in range(PROTOCOL['timing_rounds']):
        order=list(pairs)
        random.Random(PROTOCOL['seed']+r).shuffle(order)
        stages += [f'timing-{arm}-{threads}-{r}' for arm,threads in order]
    return stages

def artifact(root,case,arm):
    if arm=='native': return None,'native'
    if arm=='onnx' or case['target']=='cpu' and arm=='fp32':
        return require(root,'export')['graph'],'onnx'
    if case['target']=='cpu': return require(root,'quantize')['graph'],'onnx'
    return require(root,'build-'+arm)['engine'],'tensorrt'

def baseline(root,case,threads=4):
    key='accuracy-fp32-'+str(threads)
    return require(root,key)

def configure_worker(case,threads):
    allocation_gate(case['target'])
    if case['target']=='cpu' and hasattr(os,'sched_getaffinity'):
        available=sorted(os.sched_getaffinity(0))
        if len(available)<threads: raise ValueError('Insufficient allocated CPU affinity')
        os.sched_setaffinity(0,available[:threads])
    import torch
    import cv2
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(PROTOCOL['seed'])
    if case['target']=='gpu':
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError('Requires exactly one allocated CUDA GPU')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    result=hardware()
    result.update(threads=threads,job_id=os.environ['SLURM_JOB_ID'],cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'))
    if case['target']=='gpu': result['gpu']=torch.cuda.get_device_name(0)
    return result

def accuracy(cfg,case,root,work,arm,threads):
    from models import Predictor
    from paper_diagnostics import coco_accuracy
    if arm!='native':
        require(root,'accuracy-native-4')
        if arm=='int8' or case['target']=='gpu' and arm=='fp16': baseline(root,case,threads)
        if case['target']=='gpu' and arm=='fp32': require(root,'accuracy-onnx-4')
    path,backend=artifact(root,case,arm)
    annotations=read(Path(cfg['data'])/'annotations/development.json')
    categories=sorted(r['id'] for r in annotations['categories'])
    predictor=Predictor(case,path or checkpoint(cfg,case['model']),backend,threads,categories)
    rows,loaded=images(cfg,'development',1000)
    predictions=[]
    for i,(row,image) in enumerate(zip(rows,loaded),1):
        predictions.extend(predictor(image,row['id']))
        if i%100==0: print(f'Accuracy {i}/1000',flush=True)
    if not predictions: raise ValueError('No detections')
    write(work/'predictions.json',predictions)
    metrics=coco_accuracy(annotations,predictions,[r['id'] for r in rows])
    if arm in ('fp32','onnx'):
        reference=require(root,'accuracy-native-4')['accuracy']
        ap_gate(reference,metrics,PROTOCOL['export_max_ap_difference_points'],PROTOCOL['export_max_apsmall_difference_points'])
    return {'accuracy':metrics,'backend':backend,'image_ids':[r['id'] for r in rows],
            'artifact_sha256':sha(path or checkpoint(cfg,case['model'])),
            'bytes':Path(path or checkpoint(cfg,case['model'])).stat().st_size}

def timing(cfg,case,root,work,arm,threads,round_index):
    import numpy as np
    import torch
    from models import Predictor,preprocess
    measured=require(root,f'accuracy-{arm}-{threads}')
    reference=baseline(root,case,threads)
    if 100*(reference['accuracy']['AP']-measured['accuracy']['AP'])>PROTOCOL['timing_max_ap_loss_points']:
        raise ValueError('Accuracy loss exceeds declared timing gate; retain AP but do not present speed as useful')
    path,backend=artifact(root,case,arm)
    categories=sorted(r['id'] for r in read(Path(cfg['data'])/'annotations/development.json')['categories'])
    predictor=Predictor(case,path,backend,threads,categories)
    rows,loaded=images(cfg,'development',128)
    for i in range(PROTOCOL['warmup']): predictor(loaded[i],rows[i]['id'])
    e2e=[]
    for rep in range(3):
        for row,image in zip(rows,loaded):
            if case['target']=='gpu': torch.cuda.synchronize()
            start=time.perf_counter_ns()
            predictor(image,row['id'])
            if case['target']=='gpu': torch.cuda.synchronize()
            e2e.append(dict(repeat=rep,image_id=row['id'],ms=(time.perf_counter_ns()-start)/1e6))
    prepared=[preprocess(im,case['model'],case['size']) for im in loaded]
    direct=[]
    def execute(tensor,measure=True):
        if backend=='onnx':
            start=time.perf_counter_ns()
            out=predictor.model.run(None,{predictor.model.get_inputs()[0].name:tensor})
            elapsed=(time.perf_counter_ns()-start)/1e6
        else:
            engine,stream=predictor.model,predictor.stream
            with torch.cuda.stream(stream):
                buffer=engine.buffers[engine.inputs[0]]
                buffer.copy_(torch.from_numpy(tensor).to(device='cuda',dtype=buffer.dtype))
            stream.synchronize()
            start,stop=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record(stream)
            engine.execute(stream)
            stop.record(stream)
            stop.synchronize()
            elapsed=start.elapsed_time(stop)
            out=[engine.buffers[n].cpu().numpy() for n in engine.outputs]
        if not all(np.isfinite(v).all() for v in out): raise ValueError('Nonfinite direct output')
        return elapsed
    for tensor in prepared[:20]: execute(tensor,False)
    for rep in range(3):
        for row,tensor in zip(rows,prepared): direct.append(dict(repeat=rep,image_id=row['id'],ms=execute(tensor)))
    write(work/'timings.json',dict(end_to_end=e2e,direct=direct))
    import resource
    return {'image_ids':[r['id'] for r in rows], 'round':round_index,'artifact_sha256':sha(path),
        'median_ms':statistics.median(r['ms'] for r in e2e),
        'p95_ms':float(np.percentile([r['ms'] for r in e2e],95)),
        'direct_median_ms':statistics.median(r['ms'] for r in direct),
        'process_peak_rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'memory_scope':'Linux process lifetime high-water RSS; includes decoded dataset, model/runtime and direct-timing inputs; not isolated inference memory'}

def summarize(cfg,case,root):
    verify_identity(read(root/'identity.json'))
    results=[]
    arms=['fp32','int8'] if case['target']=='cpu' else ['fp32','fp16']+(['int8'] if case['size']==640 else [])
    signatures=[]
    for threads in ([1,4] if case['target']=='cpu' else [4]):
        for arm in arms:
            row=dict(arm=arm,threads=threads,status='incomplete')
            try:
                acc=require(root,f'accuracy-{arm}-{threads}')
                row['accuracy']=acc['accuracy']
                workers=[require(root,f'timing-{arm}-{threads}-{i}') for i in range(5)]
                expected=read(root/'identity.json')['splits']['development']
                if acc['image_ids']!=expected or any(w['image_ids']!=expected[:128] for w in workers):
                    raise ValueError('Worker image order differs')
                if any(w['artifact_sha256']!=acc['artifact_sha256'] for w in workers):
                    raise ValueError('Accuracy/timing artifacts differ')
                sig=[cpu_signature(w['hardware']) for w in workers]
                if any(s!=sig[0] for s in sig): raise ValueError('CPU host/model/ISA differs between rounds')
                if case['target']=='gpu' and len({w['hardware']['gpu'] for w in workers})!=1:
                    raise ValueError('GPU model differs')
                signatures += sig
                row.update(status='passed',bytes=acc['bytes'],artifact_sha256=acc['artifact_sha256'],
                    median_ms=statistics.median(w['median_ms'] for w in workers),
                    median_round_p95_ms=statistics.median(w['p95_ms'] for w in workers),
                    round_medians_ms=[w['median_ms'] for w in workers],
                    direct_median_ms=statistics.median(w['direct_median_ms'] for w in workers),
                    hardware=workers[0]['hardware'])
            except Exception as error: row['reason']=str(error)
            results.append(row)
    if signatures and any(s!=signatures[0] for s in signatures):
        raise ValueError('Case timing rows use different CPU hardware/hosts')
    for row in results:
        ref_arm='fp32' if case['target']=='cpu' else 'fp16'
        ref=next((r for r in results if r['arm']==ref_arm and r['threads']==row['threads'] and r['status']=='passed'),None)
        if ref and row['status']=='passed': row['comparison_to_'+ref_arm]=decision(ref,row)
    summary={'status':'passed' if all(r['status']=='passed' for r in results) else 'partial',
             'case':case,'results':results,'AP_units':'accuracy 0-1; deltas in AP points',
             'timing_scope':PROTOCOL['timing_scope'],'direct_scope':PROTOCOL['direct_timing_scope'],
             'selection':'Exploratory development comparison; no final val2017, no training, no guaranteed positive result'}
    write(root/'summary.json',summary)
    return summary

def worker(cfg,case,root,stage):
    allocation_gate(case['target'])
    frozen=read(root/'identity.json')
    if identity(cfg,case)!=frozen: raise ValueError('Inputs, runtime or settings changed')
    if (root/'completed'/f'{stage}.json').exists():
        require(root,stage)
        print('Already passed:',stage,flush=True)
        return
    pieces=stage.split('-')
    threads=int(pieces[2]) if pieces[0] in ('accuracy','timing') else 4
    work=root/'attempts'/stage/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
    work.mkdir(parents=True,exist_ok=False)
    report={'status':'running','stage':stage,'work':str(work)}
    write(work/'status.json',report)
    try:
        report['hardware']=configure_worker(case,threads)
        if pieces[0] in ('accuracy','timing') and case['target']=='gpu' and pieces[1] in ('fp32','fp16','int8'):
            built=require(root,'build-'+pieces[1])
            if built['hardware']['gpu']!=report['hardware']['gpu']:
                raise ValueError('Engine build GPU model differs from execution GPU')
        from models import export_model,quantize_cpu
        if stage=='export':
            value=export_model(case,checkpoint(cfg,case['model']),work)
        elif stage=='quantize':
            require(root,'accuracy-fp32-4' if case['target']=='cpu' else 'accuracy-onnx-4')
            source=Path(require(root,'export')['graph'])
            if case['target']=='cpu':
                items,loaded=images(cfg,'calibration',500)
                value=quantize_cpu(source,work/'int8.onnx',case,loaded,items)
            else:
                if case['size']!=640: raise ValueError('GPU PTQ is declared only at 640')
                from int8_quantization import quantize
                quantize(source,work/'ptq',Path(cfg['calibration_manifest']),Path(cfg['calibration_images']),
                    Path(cfg['image_report']),calibration_method='percentile',percentile=99.99,calibration_count=500)
                value={'graph':str(work/'ptq/quantized.onnx')}
        elif pieces[0]=='build':
            require(root,'accuracy-onnx-4')
            arm=pieces[1]
            source=Path(require(root,'quantize' if arm=='int8' else 'export')['graph'])
            if arm=='int8':
                from int8_quantization import build_qdq
                build_qdq(source,work/'engine')
            else:
                from compare_trt_streams import build
                build(SimpleNamespace(onnx=source,output=work/'engine',precision=int(arm[2:]),mode='default'))
            value={'engine':str(work/'engine/yolo26s.engine'),'precision':arm,
                   'note':'Engine filename is a legacy container name; case/checkpoint hashes identify the actual model'}
        elif pieces[0]=='accuracy': value=accuracy(cfg,case,root,work,pieces[1],threads)
        elif pieces[0]=='timing': value=timing(cfg,case,root,work,pieces[1],threads,int(pieces[3]))
        else: raise ValueError('Unknown stage')
        report.update(value,status='passed')
        report['outputs']={str(p):sha(p) for p in work.rglob('*') if p.is_file() and p.name!='status.json'}
        write(work/'status.json',report)
        write(root/'completed'/f'{stage}.json',report)
    except Exception as error:
        report.update(status='failed',error=str(error),traceback=traceback.format_exc())
        write(work/'status.json',report)
        raise

def suite(cfg,case,settings_path):
    allocation_gate(case['target'])
    root=Path(cfg['study_root'])/'results'/case['id']
    root.mkdir(parents=True,exist_ok=True)
    frozen=identity(cfg,case)
    if (root/'identity.json').exists():
        if read(root/'identity.json')!=frozen: raise ValueError('Case identity changed; use a new study root')
    else: write(root/'identity.json',frozen)
    descriptor=os.open(root/'running.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(descriptor,str(os.getpid()).encode())
    os.close(descriptor)
    try:
        for stage in stage_sequence(case):
            pieces=stage.split('-')
            threads=pieces[2] if pieces[0] in ('accuracy','timing') else '4'
            env=dict(os.environ,OMP_NUM_THREADS=threads,MKL_NUM_THREADS=threads,OPENBLAS_NUM_THREADS=threads,NUMEXPR_NUM_THREADS=threads,YOLO_AUTOINSTALL='false')
            if case['target']=='cpu': env['CUDA_VISIBLE_DEVICES']=''
            command=[sys.executable,'-u',str(Path(__file__).resolve()),'--settings',str(settings_path),
                     '--case',case['id'],'--mode','worker','--stage',stage]
            log=root/'logs'/(stage+'-'+uuid.uuid4().hex[:8]+'.log')
            log.parent.mkdir(exist_ok=True)
            print('START',stage,flush=True)
            with log.open('w',encoding='utf-8') as output:
                code=subprocess.run(command,env=env,stdout=output,stderr=subprocess.STDOUT).returncode
            print('PASS' if code==0 else 'FAILED',stage,'log:',log,flush=True)
            # Independent precision arms proceed; prerequisites block invalid dependents.
        result=summarize(cfg,case,root)
        if result['status']!='passed': raise RuntimeError('Case incomplete: inspect summary.json and preserved attempts')
    finally: (root/'running.lock').unlink()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings',type=Path,required=True)
    parser.add_argument('--case',choices=[c['id'] for c in PROTOCOL['cases']],required=True)
    parser.add_argument('--mode',choices=['suite','worker','summarize'],default='suite')
    parser.add_argument('--stage',choices=sorted({s for c in PROTOCOL['cases'] for s in stage_sequence(c)}))
    args=parser.parse_args()
    cfg=read(args.settings)
    case=next(c for c in PROTOCOL['cases'] if c['id']==args.case)
    root=Path(cfg['study_root'])/'results'/case['id']
    if args.mode=='suite': suite(cfg,case,args.settings.resolve())
    elif args.mode=='summarize': print(summarize(cfg,case,root)['status'])
    else:
        if args.stage not in stage_sequence(case): parser.error('Stage does not belong to selected case')
        worker(cfg,case,root,args.stage)

if __name__=='__main__': main()
