"""CaPE's inference core: a posterior over causal graphs, refined by expert answers.

    likelihood.py          the expert answer model: how likely each answer about a pair is under a graph
    particle_posterior.py  the posterior, as weighted candidate graphs (particles), and its predictions
    questions.py           choosing the next system question by expected information gain
    dag_ops.py             graph checks
    utils.py               numerical helpers
"""
