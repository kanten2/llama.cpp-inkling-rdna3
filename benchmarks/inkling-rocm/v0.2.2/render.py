"""Render the scored v0.2.2 results in the white/gray/red release template."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parent

def render(data,lang,font):
    ja=lang=='ja';regular=FontProperties(fname=str(font))
    bold_path=font.with_name('meiryob.ttc');bold=FontProperties(fname=str(bold_path if bold_path.exists() else font))
    bg='#fafafa';ink='#18191b';muted='#60646b';red='#bf1536';gray='#a3a4a6'
    fig=plt.figure(figsize=(16,9),facecolor=bg)
    def text(x,y,s,size=14,heavy=False,color=ink,**kw):
        return fig.text(x,y,s,fontsize=size,fontproperties=bold if heavy else regular,color=color,**kw)
    def rule(y):fig.add_artist(plt.Line2D([.05,.95],[y,y],transform=fig.transFigure,color='#d0d1d3',linewidth=1))
    text(.05,.935,'llama.cpp  /  Windows 11 · ROCm',16,True)
    text(.95,.935,'Radeon RX 7900 XTX',16,ha='right');rule(.895)
    text(.05,.79,'Inkling 2 Mini v0.2.2',37,True)
    text(.95,.79,'24 / 24',38,True,ha='right')
    text(.95,.738,'両方式の合格数' if ja else 'passed in each mode',13,color=muted,ha='right')
    text(.05,.71,'合格した生成の速度中央値' if ja else 'Median speed of passing generations',23,True)
    text(.05,.655,'Python・日本語の採点課題12件 × 2回（各方式）' if ja else '12 scored Python / Japanese cases × 2 runs per mode',14,color=muted)
    ax=fig.add_axes([.29,.34,.64,.26],facecolor=bg)
    ax.set_xlim(0,180);ax.set_ylim(-.6,1.6);ax.set_yticks([]);ax.set_xticks([0,30,60,90,120,150,180])
    ax.tick_params(axis='x',colors=muted,labelsize=11,length=0,pad=8)
    ax.grid(axis='x',color='#dcdde0',linewidth=.7);ax.set_axisbelow(True)
    for spine in ax.spines.values():spine.set_visible(False)
    for y,key,label,color,tc in [(1,'normal','通常デコード' if ja else 'Normal decode',gray,ink),(0,'dflash2','DFlash 2',red,'white')]:
        value=data['stats'][key]['passed_only_median_tps']
        ax.barh(y,value,height=.36,color=color,zorder=3)
        ax.text(value-2,y,f'{value:.2f}',ha='right',va='center',fontsize=18,fontproperties=bold,color=tc)
        ax.text(-4,y,label,ha='right',va='center',fontsize=17,fontproperties=regular,color=ink)
    text(.93,.275,'生成トークン / 秒（tok/s）' if ja else 'generated tokens per second (tok/s)',13,color=muted,ha='right')
    text(.05,.238,'UD-Q4_K_M  /  出力上限512  /  Batch 1・greedy  /  通常クロック' if ja else
         'UD-Q4_K_M  /  output limit 512  /  Batch 1 · greedy  /  normal clocks',13)
    text(.05,.201,'入力予算512・4,096。合格出力のみ集計。prefill・モデル読み込み時間は含みません。' if ja else
         'Input budgets: 512 / 4,096. Passing outputs only. Excludes prefill and model loading.',11,color=muted)
    rule(.174)
    text(.05,.128,'今回の24組は生成ID一致。長い入力では分岐を確認済み。' if ja else
         'All 24 pairs matched token IDs here. Divergence was observed on long inputs.',13,True)
    text(.05,.084,'DFlash 2を有効にすると、通常デコードと出力が一部異なる場合があります。' if ja else
         'DFlash 2 can produce output that differs in part from normal decode.',12)
    text(.05,.038,'2026-12-01  /  実入力469–506・4,059–4,094  /  生成長58–294  /  自然終了' if ja else
         '2026-12-01  /  actual inputs 469–506 / 4,059–4,094  /  outputs 58–294  /  natural EOS',10,color=muted)
    fig.canvas.draw()
    # Catch accidental clipping of figure-level footnotes before publishing.
    bounds=fig.bbox
    for obj in fig.texts:
        box=obj.get_window_extent(fig.canvas.get_renderer())
        assert box.x0>=0 and box.x1<=bounds.width and box.y0>=0 and box.y1<=bounds.height,obj.get_text()
    fig.savefig(ROOT/f'decode-{lang}.png',dpi=120,facecolor=bg)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--font',type=Path,default=Path('C:/Windows/Fonts/meiryo.ttc'));a=p.parse_args()
    d=json.loads((ROOT/'data.json').read_text(encoding='utf-8'))
    for language in ['ja','en']:render(d,language,a.font)
