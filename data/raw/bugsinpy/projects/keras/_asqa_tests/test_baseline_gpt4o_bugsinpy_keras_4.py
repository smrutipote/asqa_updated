import unittest
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.optimizers import Optimizer

class DummyTFOptimizer(Optimizer):
    def __init__(self, optimizer):
        super(DummyTFOptimizer, self).__init__()
        self.optimizer = optimizer
        self.iterations = K.variable(0, dtype='int64', name='iterations')

    def get_updates(self, loss, params):
        grads = self.optimizer.compute_gradients(loss, var_list=params)
        self.updates = [K.update_add(self.iterations, 1)]
        opt_update = self.optimizer.apply_gradients(grads, global_step=self.iterations)
        self.updates.append(opt_update)
        return self.updates

class TestTFOptimizer(unittest.TestCase):
    def test_get_updates_with_var_list(self):
        # Create a simple variable and loss
        v = tf.Variable(1.0, name='v')
        with tf.GradientTape() as tape:
            loss = v * v

        # Use a TensorFlow optimizer
        tf_optimizer = tf.optimizers.SGD(learning_rate=0.1)
        dummy_optimizer = DummyTFOptimizer(tf_optimizer)

        # The params list must be a list of variables
        params = [v]

        # Call get_updates and check that updates are returned
        updates = dummy_optimizer.get_updates(loss, params)

        # Check that iterations variable is incremented
        K.get_session().run(tf.compat.v1.global_variables_initializer())
        initial_iter = K.get_value(dummy_optimizer.iterations)

        # Run all updates
        for update in updates:
            K.get_session().run(update)

        updated_iter = K.get_value(dummy_optimizer.iterations)

        self.assertEqual(initial_iter + 1, updated_iter)

if __name__ == '__main__':
    unittest.main()