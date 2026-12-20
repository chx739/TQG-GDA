import itertools
PROFILE='main'
SCOPE='all'
SHIFT='edge'
DATASETS=['PROTEINS'] if SCOPE=='proteins' else ['Mutagenicity','NCI1','PROTEINS']
PRIMARY='m35_w050_r100_e08'
def recipe(m=35,w=50,r=100,e=8,kind='target'):
    return dict(mask=m/100,weight=w/100,lr=r/1.e6,epochs=e,kind=kind)
def create():
    g={PRIMARY:recipe(),'src_completion':recipe(kind='source'),
       'shuffled_classes':recipe(kind='perm'),'source_ce':recipe(w=0,kind='source')}
    if PROFILE in ('quick','full'):
        axis=[(35,15,100,8),(35,150,100,8),(35,50,300,8),(50,50,100,8)]
        if PROFILE=='full':
            axis=list(itertools.product([35,50],[15,50,150],[100,300],[8]))
            axis.extend([(35,50,100,16),(35,50,300,16)])
        for m,w,r,e in axis:g[f'm{m}_w{w:03}_r{r:03}_e{e:02}']=recipe(m,w,r,e)
    return g
GRID=create()
