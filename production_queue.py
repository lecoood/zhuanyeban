"""Durable per-video work. Drafts and final templates are self-contained."""
from contextlib import contextmanager
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import monotonic
from hashlib import file_digest

import project as pj
from production_light import bake_light
from production_track import run, inspect_issues


def whole(d, count):
    return dict(d, start=0, end=count-1, segments=[], resolution='source', split_shots=False)


def missing(d, count):
    m = pj.Motion(d)
    plates=d.get('layers',{}).get('print',{}) if d.get('use_plate') else {}
    return [i for i in range(count) if i not in m.hidden and (not m.visible(i) or plates.get(i)==[])]


@contextmanager
def opened(cat, item):
    with TemporaryDirectory(dir=cat.work, prefix='校准-') as td:
        if item['draft']:
            if not Path(item['draft']).is_file():
                raise ValueError('找不到已保存的草稿，请恢复文件后重试。')
            files, raw = pj.unpack(item['draft'], td)
        else:
            src = Path(item['path'])
            if not src.is_file():
                raise FileNotFoundError('原片已移动。请重新导入同一视频。')
            info = src.stat()
            if (info.st_size,info.st_mtime_ns)!=(item['size'],item['mtime']):
                with src.open('rb') as stream:
                    if file_digest(stream,'sha256').hexdigest()!=item['digest']:
                        raise ValueError('此路径的原片已经改变，请重新导入。')
            files=[src,pj.ASSETS/'山海.png',pj.ASSETS/'窗光.jpg']
            raw=None
        with pj.Video(files[0]) as v:
            if v.count!=item['frames']:raise ValueError('原片帧数已改变。')
            state=pj.restore(raw,v) if raw else pj.fresh(v.count)
            if raw is None:
                state.update(index=min(v.count-1,int(v.fps*.8)),ratio=158)
            yield files,v,state


def save_job(cat, row_id, files, d, status, cancel=lambda:False, **fields):
    draft = cat.work/'草稿'/f'{row_id:06}.casepack'
    pj.pack(draft, files, d, cancel=cancel,replace=True)
    cat.update(row_id,status=status,error='',draft=draft,**fields)


def enqueue(cat, row_id, files, d):
    a,b=d['start'],d['end']
    if d.get('pending_shape') and (a!=0 or b+1!=cat.video(row_id)['frames']):
        raise ValueError('轮廓和开孔作用于整条视频，请点「整条」后重新制作。')
    if not any(a<=k<=b and k not in d['hidden'] for k in d['keys']):
        raise ValueError('请在所选区间内找一帧清晰的壳面，标出四角。')
    save_job(cat,row_id,files,d,'排队中')
    cat.review(row_id,'排队',f'第 {a}–{b} 帧，关键帧 {len(d["keys"])} 个')


def queued(cat, ids, progress, cancel, changed=lambda:None):
    """Run sequentially. Cooperatively pause in cancel(), restart interrupted item from its saved calibration."""
    completed=failed=0
    for j,row_id in enumerate(ids):
        if cancel():raise InterruptedError()
        row=cat.video(row_id)
        if row['status']!='排队中':continue
        cat.update(row_id,status='制作中',error='')
        changed()
        begin=monotonic()
        def tick(offset,span):
            return lambda n,t: progress(j*1000+offset+int(span*n/max(t,1)),len(ids)*1000)
        try:
            with opened(cat,row) as (files,v,d):
                segments=pj.program(d)
                if not d['keys']:raise ValueError('请先标定主壳的印刷区四角。')
                fresh,_=run(v.read,d,segments,tick(0,800),cancel)
                fresh=bake_light(v.read,fresh,segments,tick(800,180),cancel)
                fresh['pending_keys']=[i for i in fresh.get('pending_keys',[]) if
                   not d['start']<=i<=d['end'] and i not in d['hidden']]
                fresh['pending_shape']=False
                full=whole(fresh,v.count)
                issues=inspect_issues(full)
                save_job(cat,row_id,files,full,'待复核',cancel,
                         issues=issues,seconds=row['seconds']+monotonic()-begin)
                cat.review(row_id,'完成计算',f'第 {d["start"]}–{d["end"]} 帧，{len(issues)} 处待查')
            completed+=1
        except InterruptedError:
            cat.update(row_id,status='排队中')
            changed()
            raise
        except Exception as exc:
            failed+=1
            cat.update(row_id,status='失败',error=str(exc) or type(exc).__name__)
            cat.review(row_id,'制作失败',str(exc))
        changed()
        progress((j+1)*1000,len(ids)*1000)
    return f'完成 {completed} 条，失败 {failed} 条。请逐条检查画面，再确认入库。'


def approve(cat,row_id,files,d,title,category):
    row=cat.video(row_id)
    if d.get('pending_shape') or d.get('pending_keys'):
        raise ValueError('仍有未参与计算的标定，请重算后再入库。')
    count=row['frames']
    full=whole(d,count)
    gaps=missing(full,count)
    if gaps:raise ValueError(f'还有 {len(gaps)} 帧缺少轨迹，从第 {gaps[0]} 帧开始。请补标，或确认背面完全不可见。')
    if len(set(full['hidden']))>=count:raise ValueError('整条视频都不可见，无法入库。')
    name=re.sub(r'[<>:"/\\|?*\x00-\x1f]','_',title).strip(' .')[:64]
    if not name:raise ValueError('请输入模板名称。')
    if not pj.Motion(full).visible(full['index']):
        m=pj.Motion(full)
        full['index']=next(i for i in range(count) if m.visible(i))
    path=cat.library/(name+pj.SUFFIX)
    n=1
    while path.exists():
        n+=1
        path=cat.library/(f'{name} ({n})'+pj.SUFFIX)
    pj.pack(path,files,full)
    ident=cat.add_template(path,path.stem,category,approved=True)
    issues=inspect_issues(full)
    cat.update(row_id,name=path.stem,status='已入库',template_id=ident,draft=path,error='',issues=issues)
    cat.review(row_id,'已复核入库',f'{path.name}，复核 {len(issues)} 处，不可见 {len(full["hidden"])} 帧')
    return path
