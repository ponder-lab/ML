import processor as sequence

# A start-of-sequence token one past the event range, as a parameters module defines it.
event_dim = (
    sequence.RANGE_NOTE_ON
    + sequence.RANGE_NOTE_OFF
    + sequence.RANGE_TIME_SHIFT
    + sequence.RANGE_VEL
)
token_sos = event_dim + 1
