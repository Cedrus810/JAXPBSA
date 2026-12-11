"""E/E* 端点几何（MODELLER heavy.pdb，同序列）：核心 CA 叠合 RMSD 与 S1 口袋局部量。不做 PB。"""
import json
import numpy as np
def load(p):
    A={}
    for l in open(p):
        if l.startswith('ATOM'): A[(l[21],l[22:27].strip(),l[12:16].strip())]=np.array([float(l[30:38]),float(l[38:46]),float(l[46:54])])
    return A
E,S=load('modeller/E/heavy.pdb'),load('modeller/Estar/heavy.pdb')
skip={'147','148','149','149A','149B','149C','149D','149E'}|{str(i) for i in range(185,195)}|{str(i) for i in range(214,226)}|{'186A','186B','186C','186D','221A'}
core=[k for k in E if k[2]=='CA' and k[0]=='B' and k[1] not in skip and k in S]
P,Q=np.array([E[k] for k in core]),np.array([S[k] for k in core])
pc,qc=P.mean(0),Q.mean(0); H=(Q-qc).T@(P-pc); U,_,Vt=np.linalg.svd(H); d=np.sign(np.linalg.det(Vt.T@U.T))
R=Vt.T@np.diag([1,1,d])@U.T
def tr(x): return (x-qc)@R.T+pc
S2={k:tr(v) for k,v in S.items()}
rms=lambda ks: float(np.sqrt(np.mean([np.sum((E[k]-S2[k])**2) for k in ks])))
allca=[k for k in E if k[2]=='CA' and k in S2]
seg=lambda lo,hi:[k for k in allca if k[0]=='B' and k[1].rstrip('ABCDE').isdigit() and lo<=int(k[1].rstrip('ABCDE'))<=hi]
out={'core_CA_n':len(core),'core_CA_rmsd_A':rms(core),'all_CA_rmsd_A':rms(allca),
     'seg_186_194_CA_rmsd_A':rms(seg(186,194)),'seg_214_225_CA_rmsd_A':rms(seg(214,225)),'autolysis_147_149E_CA_rmsd_A':rms(seg(147,149))}
for nm,X in (('E',E),('Estar',S2)):
    g=lambda r,a:X[('B',r,a)]
    out[nm]={'CA193_CA216_A':float(np.linalg.norm(g('193','CA')-g('216','CA'))),
             'CA189_CA216_A':float(np.linalg.norm(g('189','CA')-g('216','CA'))),
             'W215_CA_shift_vs_E_A':float(np.linalg.norm(g('215','CA')-E[('B','215','CA')])),
             'W215_ring_CZ2_to_D189_CG_A':float(np.linalg.norm(g('215','CZ2')-g('189','CG')))}
json.dump(out,open('step2_geometry.json','w'),indent=1); print(json.dumps(out,indent=1))
