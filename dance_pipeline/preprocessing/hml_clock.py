from pathlib import Path
import math

def frame_range(index, raw_length, raw_fps):
    """Reproduce the captioned archive's original 20fps indexing, then recover wall time."""
    if not math.isfinite(raw_fps) or raw_fps < 20:
        raise ValueError(f'Unsupported AMASS capture rate {raw_fps}')
    stride = int(raw_fps / 20)
    downsampled = range(0, raw_length, stride)
    trims = {'Eyes_Japan_Dataset': 60, 'MPI_HDM05': 60, 'TotalCapture': 20,
             'MPI_Limits': 20, 'Transitions_mocap': 10}
    collection = Path(index['source_path']).parts[1]
    # Negative end (including -1) means Python slice semantics in the official notebook.
    return downsampled[trims.get(collection, 0):][int(index['start_frame']):int(index['end_frame'])]
