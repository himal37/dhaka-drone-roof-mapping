"""Write the person's checked answers into the label file. The draft label stays in `label_draft`."""
import json,sys,geopandas as gpd,os,shutil
G='../labels/bosila_roofs.gpkg';A='../labels/checked_answers.json'
L=dict(C='concrete',M='metal_sheet',U='construction',O='other_roof',N='not_roof',X='unsure')
p=gpd.read_file(G,layer='roof_pieces');b=gpd.read_file(G,layer='blocks')
if 'label_draft' not in p:p.insert(1,'label_draft',p.label)
for a in json.load(open(A)).values():p.loc[a['piece'],['label','checked']]=[L[a['answer']],'yes']
t='new.gpkg'
if os.path.exists(t):os.remove(t)
p.to_file(t,layer='roof_pieces',driver='GPKG');b.to_file(t,layer='blocks',driver='GPKG');shutil.move(t,G)
q=p[p.checked=='yes'];print(len(q),'checked; changed',(q.label!=q.label_draft).sum());print(q[q.label!=q.label_draft].groupby(['label_draft','label']).size())
t=p[p.block=='test'];print('test pieces',len(t),'area share checked',t.area_m2[t.checked=='yes'].sum()/t.area_m2.sum())
