import unittest
from unittest.mock import MagicMock

class DummyLayer:
    def __init__(self):
        self.get_updates_for = MagicMock(return_value=['update1'])
        self.get_losses_for = MagicMock(return_value=['loss1'])

class Wrapper:
    def get_updates_for(self, inputs=None):
        return ['wrapper_update']
    def get_losses_for(self, inputs=None):
        return ['wrapper_loss']

class Bidirectional(Wrapper):
    def __init__(self, forward_layer, backward_layer):
        self.forward_layer = forward_layer
        self.backward_layer = backward_layer

    def get_updates_for(self, inputs=None):
        forward_updates = self.forward_layer.get_updates_for(inputs)
        backward_updates = self.backward_layer.get_updates_for(inputs)
        return (super(Wrapper, self).get_updates_for(inputs) +
                forward_updates + backward_updates)

    def get_losses_for(self, inputs=None):
        forward_losses = self.forward_layer.get_losses_for(inputs)
        backward_losses = self.backward_layer.get_losses_for(inputs)
        return (super(Wrapper, self).get_losses_for(inputs) +
                forward_losses + backward_losses)

class TestBidirectional(unittest.TestCase):
    def test_get_updates_for(self):
        forward = DummyLayer()
        backward = DummyLayer()
        bidi = Bidirectional(forward, backward)
        updates = bidi.get_updates_for('input')
        # Expected: Wrapper.get_updates_for + forward.get_updates_for + backward.get_updates_for
        self.assertIn('update1', updates)
        self.assertEqual(len(updates), 3)  # wrapper_update + 2*update1

    def test_get_losses_for(self):
        forward = DummyLayer()
        backward = DummyLayer()
        bidi = Bidirectional(forward, backward)
        losses = bidi.get_losses_for('input')
        # Expected: Wrapper.get_losses_for + forward.get_losses_for + backward.get_losses_for
        self.assertIn('loss1', losses)
        self.assertEqual(len(losses), 3)  # wrapper_loss + 2*loss1

if __name__ == '__main__':
    unittest.main()