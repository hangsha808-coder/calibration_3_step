"""Frame-count gates are additional to, never substitutes for, capture quality."""
import numpy as np


def assess(cams, scope='bundle', min_mono=50, min_stereo=14):
    names = list(cams)
    groups = sorted({s.get('segment_id','unassigned') for c in cams.values() for s in c.get('capture_segments',[])})
    def counts(group=None):
        times = {}
        for n,c in cams.items():
            stages = c.get('capture_segments') or [{}]*len(c['times'])
            times[n] = np.array([t for t,s in zip(c['times'],stages) if group is None or s.get('segment_id','unassigned')==group])
        pairs = 0
        if len(names)==2:
            a,b = (np.sort(times[n]) for n in names)
            used=set()
            for t in a:
                pos=np.searchsorted(b,t)
                js=[j for j in (pos-1,pos) if 0<=j<len(b) and j not in used]
                if js:
                    j=min(js,key=lambda j:abs(b[j]-t))
                    if abs(b[j]-t)<=.0005:used.add(j);pairs+=1
        mono={n:len(t) for n,t in times.items()}
        return {'mono_frames':mono,'stereo_pairs':pairs,'passed':bool(len(names)==2 and min(mono.values(),default=0)>=min_mono and pairs>=min_stereo)}
    total=counts();per_group={g:counts(g) for g in groups if g not in ('unassigned','outside_protocol') and not g.startswith('transition')}
    missing=[]
    for n,c in cams.items():
        for g in c.get('required_segments',[]):
            if g not in per_group:per_group[g]=counts(g)
        if not c.get('required_segments'):missing.append(n)
    numeric=total['passed'] if scope=='bundle' else bool(per_group) and all(g['passed'] for g in per_group.values())
    return {'scope':scope,'minimum_mono_frames_per_eye':min_mono,'minimum_stereo_pairs':min_stereo,
            'pair_tolerance_ms':.5,'total':total,'groups':per_group,'missing_recorded_protocol':missing,
            'count_passed':numeric,'qualified':numeric and not missing,
            'note':'Count gates supplement existing sharpness, motion, corner quality, pose diversity and coverage checks. Missing protocol is not a pass.'}
