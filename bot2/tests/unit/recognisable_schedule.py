"""A learning-rate schedule that a test can recognise in a loaded model.

A model pickles its schedule by reference to this module, as a lineup trainer's
model pickles the trainer's own schedule, so a test that blocks this module can
check whether loading a model needs the code its schedule came from.
"""

RATE = 1e-4
"""The learning rate the schedule gives at every point of training."""


class RecognisableSchedule:
    """A constant learning rate, of a class no library defines."""

    def __call__(self, progress_remaining: float) -> float:
        return RATE
