import pytest
import numpy as np
from keras.models import Sequential
from keras.layers import Dense

def test_generator_enqueuer_exception_propagation():
    batch_size = 10
    good_batches = 3
    workers = 2

    def custom_generator():
        for i in range(good_batches):
            yield (np.random.randint(batch_size, 256, (50, 2)),
                   np.random.randint(batch_size, 12, 50))
        raise RuntimeError("Test induced error")

    model = Sequential()
    model.add(Dense(1, input_shape=(2,)))
    model.compile(loss='mse', optimizer='adadelta')

    # Test fit_generator with multiprocessing=True raises RuntimeError
    with pytest.raises(RuntimeError) as excinfo:
        model.fit_generator(custom_generator(), steps_per_epoch=good_batches + 1, epochs=1,
                            workers=workers, use_multiprocessing=True)
    assert "Test induced error" in str(excinfo.value)

    # Test fit_generator with multiprocessing=False raises RuntimeError
    with pytest.raises(RuntimeError) as excinfo:
        model.fit_generator(custom_generator(), steps_per_epoch=good_batches + 1, epochs=1,
                            use_multiprocessing=False)
    assert "Test induced error" in str(excinfo.value)

    # Test evaluate_generator with multiprocessing=True raises RuntimeError
    with pytest.raises(RuntimeError) as excinfo:
        model.evaluate_generator(custom_generator(), steps=good_batches * workers + 1,
                                 workers=workers, use_multiprocessing=True)
    assert "Test induced error" in str(excinfo.value)

    # Test evaluate_generator with multiprocessing=False raises RuntimeError
    with pytest.raises(RuntimeError) as excinfo:
        model.evaluate_generator(custom_generator(), steps=good_batches + 1,
                                 use_multiprocessing=False)
    assert "Test induced error" in str(excinfo.value)

    # Test predict_generator with multiprocessing=True raises RuntimeError
    model = Sequential()
    model.add(Dense(1, input_shape=(2,)))
    model.compile(loss='mse', optimizer='adadelta')

    with pytest.raises(RuntimeError) as excinfo:
        model.predict_generator(custom_generator(), steps=good_batches * workers + 1,
                                workers=workers, use_multiprocessing=True)
    assert "Test induced error" in str(excinfo.value)

    # Test predict_generator with multiprocessing=False raises RuntimeError
    with pytest.raises(RuntimeError) as excinfo:
        model.predict_generator(custom_generator(), steps=good_batches + 1,
                                use_multiprocessing=False)
    assert "Test induced error" in str(excinfo.value)
