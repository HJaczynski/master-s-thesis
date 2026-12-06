"""Pure-Python operating-point metrics; COCO AP is calculated separately."""
from collections import defaultdict
import math


def iou(a,b):
    x=max(a[0],b[0]); y=max(a[1],b[1])
    w=max(0,min(a[0]+a[2],b[0]+b[2])-x); h=max(0,min(a[1]+a[3],b[1]+b[3])-y)
    intersection=w*h; union=a[2]*a[3]+b[2]*b[3]-intersection
    return intersection/union if union>0 else 0


def visibility(gt,predictions,size,conf=.25,threshold=.5):
    images={x['id']:x for x in gt['images']}; truth=defaultdict(list); pred=defaultdict(list)
    bins={k:{'gt':0,'matched':0} for k in ('lt16','16to32','ge32')}
    for a in gt['annotations']: truth[a['image_id']].append(a)
    for p in predictions:
        if p['score']>=conf: pred[p['image_id']].append(p)
    tp=fp=0
    for image_id,im in images.items():
        annotations=truth[image_id]; matched=set()
        for p in sorted(pred[image_id],key=lambda p:-p['score']):
            candidates=[(iou(p['bbox'],a['bbox']),j) for j,a in enumerate(annotations) if j not in matched]
            overlap,j=max(candidates,default=(0,-1))
            if overlap>=threshold: matched.add(j); tp+=1
            else: fp+=1
        gain=min(size/im['width'],size/im['height'])
        for j,a in enumerate(annotations):
            side=math.sqrt(a['bbox'][2]*a['bbox'][3])*gain
            b='lt16' if side<16 else ('16to32' if side<32 else 'ge32')
            bins[b]['gt']+=1; bins[b]['matched']+=int(j in matched)
    for value in bins.values(): value['recall']=value['matched']/value['gt'] if value['gt'] else None
    total=sum(v['gt'] for v in bins.values())
    return dict(conf=conf,matching_iou=threshold,tp=tp,fp=fp,fn=total-tp,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/total if total else None,size_bins=bins)


def ap(gt,predictions):
    import contextlib,io
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        truth=COCO(); truth.dataset=gt; truth.createIndex()
        if predictions: detected=truth.loadRes(predictions)
        else:
            detected=COCO(); detected.dataset={**gt,'annotations':[]}; detected.createIndex()
        ev=COCOeval(truth,detected,'bbox'); ev.params.imgIds=[r['id'] for r in gt['images']]
        ev.evaluate(); ev.accumulate(); ev.summarize()
    names=['AP','AP50','AP75','APsmall','APmedium','APlarge','AR1','AR10','AR100','ARsmall','ARmedium','ARlarge']
    return dict(zip(names,map(float,ev.stats)))


def report(gt,predictions,size):
    videos={}
    for video in sorted({r['video'] for r in gt['images']}):
        ids={r['id'] for r in gt['images'] if r['video']==video}
        sub={**gt,'images':[r for r in gt['images'] if r['id'] in ids],
             'annotations':[r for r in gt['annotations'] if r['image_id'] in ids]}
        predictions_sub=[p for p in predictions if p['image_id'] in ids]
        videos[video]={'metrics':ap(sub,predictions_sub),'operating_point':visibility(sub,predictions_sub,size)}
    return {'metrics':ap(gt,predictions),'operating_point':visibility(gt,predictions,size),'per_video':videos,
            'images':len(gt['images']),'detections':len(predictions),'coco_maxDets':[1,10,100]}
