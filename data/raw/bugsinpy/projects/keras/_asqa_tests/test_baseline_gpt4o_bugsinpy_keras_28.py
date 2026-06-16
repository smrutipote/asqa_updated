import numpy as np
import pytest
from keras.preprocessing.sequence import TimeseriesGenerator

def test_timeseries_generator_start_index_greater_than_end_index():
    data = np.arange(10)
    targets = np.arange(10)
    # start_index > end_index should raise ValueError
    with pytest.raises(ValueError) as excinfo:
        gen = TimeseriesGenerator(data, targets, length=2, start_index=8, end_index=5)
    assert '`start_index+length' in str(excinfo.value)

def test_timeseries_generator_len_and_getitem():
    data = np.arange(20)
    targets = np.arange(20)
    gen = TimeseriesGenerator(data, targets, length=3, start_index=0, end_index=19, batch_size=4, stride=1)
    length = len(gen)
    assert length > 0
    batch_samples, batch_targets = gen[0]
    assert batch_samples.shape[0] <= 4
    assert batch_targets.shape[0] <= 4
    # Check that indices are within start_index and end_index
    for sample in batch_samples:
        assert sample[0] >= 0 and sample[-1] <= 19

def test_timeseries_generator_shuffle():
    data = np.arange(30)
    targets = np.arange(30)
    gen = TimeseriesGenerator(data, targets, length=2, start_index=0, end_index=29, batch_size=5, shuffle=True)
    batch_samples, batch_targets = gen[0]
    assert batch_samples.shape[0] <= 5
    assert batch_targets.shape[0] <= 5
    # Check that indices are within start_index and end_index
    for sample in batch_samples:
        assert sample[0] >= 0 and sample[-1] <= 29

if __name__ == '__main__':
    test_timeseries_generator_start_index_greater_than_end_index()
    test_timeseries_generator_len_and_getitem()
    test_timeseries_generator_shuffle()
    print('All tests passed.')
