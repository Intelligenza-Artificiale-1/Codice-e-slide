import bnlearn as bn

edges = [('Giocare','Pioggia'), ('Giocare','Vento')]

from pgmpy.factors.discrete import TabularCPD

cpt_giocare = TabularCPD(variable='Giocare',
                         variable_card=2,
                         values=[[0.1],
                                 [0.9]])

cpt_pioggia = TabularCPD(variable='Pioggia',
                         variable_card=2,
                         evidence=['Giocare'],
                         evidence_card=[2],
                         values=[[0.3, 0.6],
                                 [0.7, 0.4]])

cpt_vento = TabularCPD(variable='Vento', variable_card=2,
                       evidence=['Giocare'],
                        evidence_card=[2],
                       values=[[0.85, 0.95],
                               [0.15, 0.05]])


dag = bn.make_DAG(edges, CPD=[cpt_giocare, cpt_pioggia, cpt_vento])

result = bn.inference.fit(model=dag, variables=['Giocare'], evidence={'Vento':1, 'Pioggia':1}, verbose=0, plot=True)

print(result)