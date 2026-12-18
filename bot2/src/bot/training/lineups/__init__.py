"""The lineup trainer: one learner trained on many lineups' rooms at once.

A lineup spec (`spec`) names a run's starting model, lineups, schedules, rewards,
intervals and seed. Each lineup's rooms are stepped in a worker process of its own
(`worker`, `vec_env`), whose frozen opponents run in numpy (`numpy_policy`) and are
drawn per episode for each seat (`seats`). `trainer.LineupTrainer` owns the learner
and registers its snapshots into the run's registry, as self-play does.

Import from the submodules. This module imports none of them, because a worker
process imports `worker` without torch.
"""
