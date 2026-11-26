"""Vẽ TN1 và TN2 từ results_merge/ và results_shuffle/ (không huấn luyện lại)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--merge-dir', type=Path, default=Path('results_merge'))
parser.add_argument('--shuffle-dir', type=Path, default=Path('results_shuffle'))
parser.add_argument('--out-dir', type=Path, default=Path('figures_ewc'))
args = parser.parse_args()

def load(folder, prefix):
    rows = []
    for seed in range(3):
        name = f'{prefix}_test_t10_e10_lambda30_lr0.1_bs128_seed{seed}.json'
        path = folder / name
        if not path.is_file():
            path = folder / (name + '.txt')
        if not path.is_file():
            parser.error(f'Không thấy {folder / name} (hoặc bản .json.txt).')
        row = json.loads(path.read_text(encoding='utf-8-sig'))
        expected = dict(dataset='permuted_mnist', seed=seed, n_tasks=10, epochs=10,
                        lr=0.1, batch_size=128, holdout='test', **{'lambda': 30})
        if any(row['config'].get(k) != v for k, v in expected.items()):
            parser.error(f'Cấu hình không đúng với thí nghiệm: {path}')
        rows.append(row)
    return rows

one, two = load(args.merge_dir, 'merge'), load(args.shuffle_dir, 'shuffle')
def matrices(rows, method):
    a = np.array([r[method]['acc'] for r in rows])
    assert a.shape == (3, 10, 10) and np.all((0 <= a) & (a <= 1))
    return a

sep, merged = matrices(one, 'separate'), matrices(one, 'merged')
real, shuffled = matrices(two, 'real_fisher'), matrices(two, 'shuffled_fisher')
assert np.array_equal(real, merged) and np.array_equal(real[:,0], shuffled[:,0])
assert all(all(b['config'][k] == v for k,v in a['config'].items()) for a,b in zip(one,two))
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'text.color':'#142838',
    'axes.labelcolor':'#304759', 'xtick.color':'#304759', 'ytick.color':'#304759',
    'axes.spines.top':False, 'axes.spines.right':False, 'axes.edgecolor':'#bac8d2',
    'axes.titleweight':'bold', 'savefig.facecolor':'white'})
blue, orange = '#17688a', '#a74420'
tasks = np.arange(1,11)
mask = np.triu(np.ones((10,10), dtype=bool), 1)

def canvas(title, subtitle):
    fig = plt.figure(figsize=(12,6.65))
    fig.text(.071,.945,title,fontsize=21,weight='bold')
    fig.text(.072,.894,subtitle,fontsize=10.5,color='#436073')
    grid = fig.add_gridspec(1, 2, left=.075,right=.965,bottom=.17,top=.79,width_ratios=[1.15,1],wspace=.37)
    return fig,fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1])

def heat(fig, ax, diff, limit, title):
    d = diff.mean(axis=0)*100
    assert np.abs(d[~mask]).max() <= limit
    values = np.ma.array(d,mask=mask)
    cmap = matplotlib.colormaps['RdBu'].copy()
    cmap.set_bad('#f0f3f5')
    norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
    im=ax.imshow(values,cmap=cmap,norm=norm,interpolation='nearest')
    ax.set_title(title,loc='left',pad=10,fontsize=12)
    ax.set(xlabel='Task được đánh giá',ylabel='Sau khi học task',xticks=range(10),yticks=range(10),xticklabels=tasks,yticklabels=tasks)
    ax.tick_params(length=0)
    for spine in ax.spines.values(): spine.set_visible(False)
    for t,j in zip(*np.where(~mask)):
        rgb=cmap(norm(d[t,j]))[:3]
        lum=np.dot(rgb,[.2126,.7152,.0722])
        value = 0. if abs(d[t,j]) < .005 else d[t,j]
        label = f'{value:+.2f}' if limit <= 2 else f'{value:+.1f}'
        if value == 0: label = '0.00' if limit <= 2 else '0.0'
        ax.text(j,t,label,ha='center',va='center',fontsize=7.4,color='white' if lum < .47 else '#142838')
    cb=fig.colorbar(im,ax=ax,fraction=.044,pad=.032,shrink=.93)
    cb.set_label('Điểm phần trăm',fontsize=9)
    cb.outline.set_visible(False)
    return d

def finish(fig,name,note):
    fig.text(.072,.073,note,fontsize=9,color='#436073',va='top',linespacing=1.5)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_dir/name,dpi=250)
    print(f'Đã lưu: {args.out_dir/name}')
    plt.close(fig)

fig,ax,bx=canvas('TN1  |  Gộp penalty EWC', 'Permuted MNIST · 10 task · λ = 30 · 3 cặp seed (0–2)')
d1=heat(fig,ax,merged-sep,1,'A. Chênh accuracy: gộp − tách')
for k,label,color in [('separate','EWC tách',blue),('merged','EWC gộp',orange)]:
    mem=np.array([r[k]['persistent_penalty_bytes_before_task'] for r in one]); assert np.all(mem==mem[0]); mb=mem[0]/1e6
    bx.plot(tasks,mb,'o-',color=color,label=label,lw=2,ms=4)
    bx.annotate(f'{mb[-1]:.2f} MB',(10,mb[-1]),xytext=(-5,9),textcoords='offset points',ha='right',color=color,weight='bold')
bx.set_title('B. Dung lượng trạng thái penalty',loc='left',pad=10,fontsize=12)
bx.set(xlabel='Ngay trước khi học task',ylabel='Fisher + điểm neo (MB)',xticks=tasks,ylim=(-1,40))
bx.grid(axis='y',color='#e0e8ed');bx.set_axisbelow(True);bx.legend(loc='upper left',frameon=False)
finish(fig,'TN1_gop_penalty.png','A: Trung bình chênh lệch theo cặp seed; ô xám là task chưa học. Hai hình TN1 và TN2 dùng thang màu khác nhau.\nB: Chỉ tính tensor Fisher + điểm neo giữ lại, không phải tổng RAM/VRAM; 1 MB = 1.000.000 byte.')

fig,ax,bx=canvas('TN2  |  Xáo vị trí Fisher', 'Permuted MNIST · 10 task · λ = 30 · 3 cặp seed (0–2)')
d2=heat(fig,ax,real-shuffled,40,'A. Chênh accuracy: Fisher thật − xáo')
for a,label,color in [(real,'Fisher thật',blue),(shuffled,'Fisher xáo',orange)]:
    old = 100*np.stack([a[:,t,:t].mean(axis=1) for t in range(1,10)],axis=1)
    mu=old.mean(axis=0); sd=old.std(axis=0,ddof=1)
    bx.fill_between(tasks[1:],mu-sd,mu+sd,color=color,alpha=.15,linewidth=0)
    bx.plot(tasks[1:],mu,'o-',color=color,label=label,lw=2,ms=4)
    bx.annotate(f'{mu[-1]:.1f}%',(10,mu[-1]),xytext=(-6,8),textcoords='offset points',ha='right',color=color,weight='bold')
bx.set_title('B. Accuracy trên các task cũ',loc='left',pad=10,fontsize=12)
bx.set(xlabel='Sau khi học task',ylabel='Accuracy trung bình (%)',xticks=tasks[1:],ylim=(68,101))
bx.grid(axis='y',color='#e0e8ed');bx.set_axisbelow(True);bx.legend(loc='lower left',frameon=False)
finish(fig,'TN2_xao_Fisher.png','A: Số dương nghĩa là Fisher thật có accuracy cao hơn; ô xám là task chưa học. Trung bình theo cặp seed.\nB: Không tính task vừa học; dải mờ là ±1 độ lệch chuẩn qua 3 seed.')
for d in (d1,d2):
    idx=np.unravel_index(np.argmax(np.where(mask,0,np.abs(d))),d.shape)
    print('Observed cell range', d[~mask].min(), d[~mask].max(), 'largest cell', tuple(i+1 for i in idx), d[idx])
print('TN2 final old-task averages (%)',100*real[:,-1,:-1].mean(),100*shuffled[:,-1,:-1].mean())
