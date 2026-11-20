import os
from collections import Counter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
train_dir = os.path.join(PROJECT_ROOT, '02_dataset_yolo', 'labels', 'train')
val_dir = os.path.join(PROJECT_ROOT, '02_dataset_yolo', 'labels', 'val')

names = ['xoai_xanh', 'xoai_chin', 'thanh_long_xanh', 'thanh_long_chin', 'sau_rieng_chin',
         'ca_chua_xanh', 'ca_chua_chin', 'benh_than_thu', 'benh_dom_rong', 'benh_nam_hong',
         'benh_suong_mai', 'oi_xanh', 'oi_chin', 'chuoi_xanh', 'chuoi_chin']

def count_cls(d):
    cnt = Counter()
    for f in os.listdir(d):
        if not f.endswith('.txt'): continue
        with open(os.path.join(d, f), 'r') as fp:
            for line in fp:
                cls = int(line.split()[0])
                cnt[cls] += 1
    return cnt

train_cnt = count_cls(train_dir)
val_cnt = count_cls(val_dir)

print('CLASS DISTRIBUTION')
print('='*60)
for i in range(15):
    tr = train_cnt.get(i, 0)
    va = val_cnt.get(i, 0)
    print(f'{i:2d} {names[i]:20s}  train={tr:4d}  val={va:3d}')
print('='*60)
print(f'Total: train={sum(train_cnt.values())} val={sum(val_cnt.values())}')
