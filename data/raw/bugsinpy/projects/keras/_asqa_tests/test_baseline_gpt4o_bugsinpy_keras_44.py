import unittest
from keras.layers import RNN, Layer
from keras import backend as K

class DummyCell(Layer):
    def __init__(self, trainable=True):
        super(DummyCell, self).__init__()
        self._trainable = trainable
        self._trainable_weights = ['trainable_weight'] if trainable else []
        self._non_trainable_weights = ['non_trainable_weight'] if not trainable else []
        self.weights = ['weight1', 'weight2']

    @property
    def trainable(self):
        return self._trainable

    @property
    def trainable_weights(self):
        return self._trainable_weights

    @property
    def non_trainable_weights(self):
        return self._non_trainable_weights

class TestRNNWeights(unittest.TestCase):
    def test_trainable_weights_when_rnn_not_trainable(self):
        cell = DummyCell(trainable=True)
        rnn = RNN(cell)
        rnn.trainable = False
        # When RNN is not trainable, trainable_weights should be empty
        self.assertEqual(rnn.trainable_weights, [])

    def test_non_trainable_weights_when_rnn_not_trainable(self):
        cell = DummyCell(trainable=True)
        rnn = RNN(cell)
        rnn.trainable = False
        # When RNN is not trainable, non_trainable_weights should be cell.weights
        self.assertEqual(rnn.non_trainable_weights, cell.weights)

    def test_trainable_weights_when_rnn_trainable(self):
        cell = DummyCell(trainable=True)
        rnn = RNN(cell)
        rnn.trainable = True
        self.assertEqual(rnn.trainable_weights, cell.trainable_weights)

    def test_non_trainable_weights_when_rnn_trainable(self):
        cell = DummyCell(trainable=True)
        rnn = RNN(cell)
        rnn.trainable = True
        self.assertEqual(rnn.non_trainable_weights, cell.non_trainable_weights)

if __name__ == '__main__':
    unittest.main()
