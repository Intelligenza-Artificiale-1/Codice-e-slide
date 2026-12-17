import bnlearn as bn
from pgmpy.factors.discrete import TabularCPD

edges = [ ('Disp', 'Acquisto'), ('Passato', 'Acquisto'),
          ('Pub', 'Passato'), ('Sugg', 'Passato') ]

# 0-> Desktop; 1-> Mobile
cpt_disp = TabularCPD(variable='Disp', variable_card=2,
                      values=[[0.65],[0.35]])
cpt_pub  = TabularCPD(variable='Pub', variable_card=2,
                      values=[[0.97],[0.03]])
cpt_sugg = TabularCPD(variable='Sugg', variable_card=2,
                      values=[[0.3],[0.7]])

cpt_passato = TabularCPD(variable='Passato',
        variable_card=2,
        evidence=['Pub', 'Sugg'], evidence_card=[2, 2],
        values=[[0.9, 0.9, 0.9, 0.6],
                [0.1, 0.1, 0.1, 0.4]])
                        
cpt_acquisto = TabularCPD(variable='Acquisto',
        variable_card=2,
        evidence=['Disp','Passato'],
        evidence_card=[2, 2],
        values=[[0.8, 0.5, 0.9, 0.9],
                [0.2, 0.5, 0.1, 0.1]])

dag = bn.make_DAG(DAG=edges, CPD=[cpt_disp, cpt_pub, cpt_sugg, cpt_passato, cpt_acquisto])

result = bn.inference.fit(model=dag, variables=['Acquisto'], evidence={'Disp':0, 'Sugg':1})