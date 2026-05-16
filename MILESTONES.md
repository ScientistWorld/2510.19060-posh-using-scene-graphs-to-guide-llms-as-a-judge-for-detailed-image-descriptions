# Reproduction Milestones

**Current: method_runs**

## Progress Log
- Iteration 1 (method_runs): Implementation audited and verified complete.
- Iteration 2: First job failed — /home/user/wheels is login-node only, not accessible inside overlay container. Moving all pip installs to /opt/wheels (baked into SIF). PYTHONPATH=/opt/wheels in %environment. Removing datasets (not used in eval). Retry.
  - Scikit-learn Cython compilation failed in %post. Moved all pip to setup.sh. Build succeeded but still got `ModuleNotFoundError: No module named 'posh'` — /opt/wheels empty in container.
  - Root cause: setup_wrapper.sh had hardcoded path `/scratch/...` that doesn't exist from container's view. Fixed to `/home/user/environment/setup.sh`. Now setup.sh installs to both /opt/wheels (overlay) and /home/user/wheels (bind mount). PYTHONPATH=/home/user/wheels in run.sh.

## Stop Justification
- Completed at milestone `method_runs`.
