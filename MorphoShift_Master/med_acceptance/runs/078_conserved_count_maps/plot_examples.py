"""Plot one median-improvement example from each held-out genus."""

from io import BytesIO
import math
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

OUT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mpl_cache'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

SAMS=OUT.parent/'075_sams_cell_count'


def canvas(image,center):
    w,h=image.size
    side=math.ceil(max(w,h)*1.12)
    padding=((side-w)//2,(side-h)//2)
    corners=[image.getpixel(pt) for pt in ((0,0),(w-1,0),(0,h-1),(w-1,h-1))]
    padded=Image.new('L',(side,side),int(np.median(corners)))
    padded.paste(image,padding)
    prepared=padded.resize((232,232),Image.Resampling.BICUBIC).crop((4,4,228,228))
    return prepared, ((center*np.array([w,h])+padding)*232/side-4)*7/224


def main():
    rows=pd.read_csv(OUT/'per_crop.csv')
    raw=pd.read_csv(SAMS/'manifest.csv').set_index('ROI')
    with np.load(OUT/'count_maps.npz',allow_pickle=False) as payload:
        np.testing.assert_array_equal(payload['ROI'],rows.ROI)
        maps={key:payload[key] for key in ('truth','total_grid','box_grid')}
    fig,axes=plt.subplots(4,4,figsize=(10.8,10.8),layout='constrained')
    examples=[]
    chart_titles=('Annotated crop','Reference cells per tile','Totals-only allocation','Box-trained allocation')
    for ax,title in zip(axes[0],chart_titles):
        ax.set_title(title,fontsize=10,fontweight='bold',pad=9)
    with ZipFile(SAMS/'sams_3c7c055.zip') as archive:
        for axis,(genus,group) in zip(axes,rows.groupby('genus'),strict=True):
            difference=group.total_grid_occupied_mae-group.box_grid_occupied_mae
            k=group.assign(distance=(difference-difference.median()).abs()).sort_values(['distance','ROI']).index[0]
            record=raw.loc[rows.loc[k,'ROI']]
            examples.append(rows.loc[k,['ROI','genus','count','pooled']])
            boxes=np.loadtxt(BytesIO(archive.read(record.annotations)),ndmin=2)
            with Image.open(BytesIO(archive.read(record.path))) as image:
                prepared,p=canvas(image.convert('L'),boxes[:,1:3])
            measured=np.bincount((np.floor(p[:,1])*7+np.floor(p[:,0])).astype(int),minlength=49)
            np.testing.assert_array_equal(measured,maps['truth'][k])
            axis[0].imshow(prepared,cmap='gray',vmin=0,vmax=255,extent=(0,7,7,0))
            axis[0].scatter(p[:,0],p[:,1],s=19,facecolors='none',edgecolors='#52e2e3',linewidths=1.1)
            axis[0].set_ylabel(f'{genus.capitalize()}\n{record["count"]} annotated cells',fontsize=9)
            top=max(maps[key][k].max() for key in maps)
            for ax,v in zip(axis[1:],maps.values()):
                mn=v[k].reshape(7,7)
                art=ax.imshow(mn,vmin=0,vmax=top,cmap='viridis',interpolation='nearest',extent=(0,7,7,0))
                ax.text(6.81,6.82,f'Sum {mn.sum():.1f}',ha='right',va='bottom',fontsize=8,c='white',
                        bbox={'boxstyle':'square,pad=0.25','fc':'#111111','ec':'none','alpha':.84})
            fig.colorbar(art,ax=axis[1:],shrink=.65,aspect=18,label='Cells per tile')
            for ax in axis:
                ax.set(xticks=range(1,7),yticks=range(1,7),xlim=(0,7),ylim=(7,0))
                ax.tick_params(left=False,bottom=False,labelleft=False,labelbottom=False)
                ax.grid(color='#dddddd',alpha=.29,linewidth=.5)
    fig.suptitle('Same predicted total, different evidence on the grid',fontsize=15,fontweight='bold')
    fig.savefig(OUT/'count_map_examples.png',dpi=180,facecolor='white')
    pd.DataFrame(examples).to_csv(OUT/'figure_examples.csv',index=False)
    plt.close(fig)


if __name__=='__main__':
    main()
