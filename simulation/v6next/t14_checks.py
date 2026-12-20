"""Control the evaluation on a few available training rooms, with temporary outputs."""
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
import t14_eval as e
import t14_fit as t

def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        rows=t.w.read(t.OUT/'train.json')[:3]
        with patch.object(t,'OUT',root),patch.object(e,'OUT',root),patch.object(t,'hashes',return_value={}):
            t.save('lock.json',{})
            t.save('audit_train.json',dict(visible=0,intersections=0))
            t.save('train.json',rows)
            states={k:[t.FocusSearch(k=='full').state_dict()] for k in ['map','full']}
            torch.save(states,root/'focus.pt')
            z=t.extract('train')
            t.choose(states,z)
            e.run('train')
            assert t.w.read(root/'train_report.json')['walks']==24
    print('End-to-end temporary pipeline passed')
if __name__=='__main__':main()
