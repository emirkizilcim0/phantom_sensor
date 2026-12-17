"""Build a standalone local replay of every trial from the separate region check."""
import base64
import json
from pathlib import Path
import numpy as np
from region_plan import NAMES, BASE
from transfer_plan import ROOT

DOCS=ROOT/'docs/reports/v6_transfer_2026-12-16'


def build():
    DOCS.mkdir(parents=True,exist_ok=True)
    with np.load(BASE/'outputs.npz') as d:
        def pack(x):
            return base64.b64encode(x.astype('uint8').tobytes()).decode('ascii')
        locations=np.stack([d[k] for k in ('target','fusion_mean','fusion','context')],axis=1)
        data=dict(names=NAMES,rows=d['rows'][:,[0,1,3]].astype(int).tolist(),xy=locations.round(4).astype(float).tolist(),
                  poses=d['poses'].tolist(),maps=pack(d['maps'].argmax(1)),
                  scores=pack(np.clip(d['fusion_pred']*255,0,255).round()))
    html=Path(__file__).with_name('transfer_replay.html').read_text(encoding='utf8')
    (DOCS/'replay.html').write_text(html.replace('/*PAYLOAD*/',json.dumps(data,separators=(',',':'))),encoding='utf8')


if __name__=='__main__':
    build()
