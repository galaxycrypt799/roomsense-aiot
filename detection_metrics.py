import numpy as np

def match_grid(boxes, gt):
    """Mỗi ngưỡng IoU ghép riêng, chọn nhãn chưa ghép tốt nhất theo thứ tự điểm giảm."""
    match = np.zeros((len(boxes), 10), dtype=bool)
    if not len(gt) or not len(boxes):
        return match
    xy1 = np.maximum(boxes[:,None,:2],gt[:,:2])
    xy2 = np.minimum(boxes[:,None,2:4],gt[:,2:])
    overlap = np.maximum(xy2-xy1, 0).prod(axis=2)
    area = (boxes[:,2:4]-boxes[:,:2]).prod(axis=1)
    area_gt = (gt[:,2:]-gt[:,:2]).prod(axis=1)
    ious = overlap / np.maximum(area[:,None]+area_gt-overlap,1e-9)
    for col, threshold in enumerate(range(50,100,5)):
        remaining = ious.copy()
        for index in np.flatnonzero(ious.max(axis=1) >= threshold/100):
            row = remaining[index]
            j = row.argmax()
            if row[j] >= threshold/100:
                match[index,col] = True
                remaining[:,j] = -1
    return match


def ap(scores, matched, n_true):
    if len(scores) == 0:
        return np.zeros(10)
    tp = matched[np.argsort(-scores, kind="stable")].cumsum(axis=0)
    precision = tp / np.arange(1,len(tp)+1)[:,None]
    envelope = np.maximum.accumulate(precision[::-1],axis=0)[::-1]
    recall = tp / n_true
    out=[]
    for col in range(10):
        idx=np.searchsorted(recall[:,col], np.arange(101)/100)
        out.append(np.append(envelope[:,col],0)[idx].mean())
    return np.array(out)
