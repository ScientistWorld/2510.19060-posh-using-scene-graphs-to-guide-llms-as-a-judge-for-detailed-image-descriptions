# Reproduction Milestones

**Current: method_runs**

## Progress Log
- Iteration 1 (method_runs): Implementation audited and verified complete.
- Iteration 2: First job failed — /home/user/wheels is login-node only, not accessible inside overlay container. Moving all pip installs to /opt/wheels (baked into SIF). PYTHONPATH=/opt/wheels in %environment. Removing datasets (not used in eval). Retry.

## Stop Justification
- Completed at milestone `method_runs`.
