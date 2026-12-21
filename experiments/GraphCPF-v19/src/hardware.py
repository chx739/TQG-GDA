"""Physical selection only. Worker CUDA visibility is a single audited UUID."""
import os
import subprocess

from config import require


def query(field):
    return subprocess.check_output(['nvidia-smi', '--query-' + field, '--format=csv,noheader,nounits'],
                                   text=True).strip().splitlines()


def select_gpu():
    cards = {}
    busy = {row.split(',')[0].strip() for row in query('compute-apps=gpu_uuid,pid')}
    for row in query('gpu=index,name,pci.bus_id,uuid,memory.total,memory.used'):
        index, model, pci, uuid, total, used = map(str.strip, row.split(','))
        if (model.endswith(('RTX 4080 SUPER','RTX 4080')) and int(total) >= 15000
                and int(used) < 512 and uuid not in busy):
            cards[index] = dict(index=index, model=model, pci=pci, uuid=uuid, memory_mib=int(total))
    selected = os.getenv('GPU', '0').split(',')
    require(len(set(selected)) == len(selected) and all(i in cards for i in selected), 'GPU unavailable or busy')
    return [cards[i] for i in selected]


def activate(card):
    os.environ['CUDA_VISIBLE_DEVICES'] = card['uuid']
    import torch
    from models import deterministic
    require(torch.__version__.split('.')[0] == '2' and torch.cuda.device_count() == 1, 'CUDA / torch 2.x required')
    props = torch.cuda.get_device_properties(0)
    require('GPU-' + str(props.uuid) == card['uuid'], 'CUDA UUID mismatch')
    deterministic(3405)
    torch.zeros(1, device='cuda')
