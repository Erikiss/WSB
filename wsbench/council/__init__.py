"""A council of models for one research idea.

Members propose WSL statements independently, review each other's statements anonymously (statements, ids and
numbers only, never another model's prose), a chair selects what to measure, WSBench measures the whole pool, and
code scores every prediction against the measurement. The record of a council is stored as JSON
(schema wsbench.council/1) under WSB_HOME/council/ and is never pruned.
"""
