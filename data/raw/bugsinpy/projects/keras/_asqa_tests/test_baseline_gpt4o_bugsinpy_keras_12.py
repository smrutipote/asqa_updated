import unittest

class SampleClass:
    def add(self, a, b):
        return a + b

class TestSampleClass(unittest.TestCase):
    def setUp(self):
        self.sample = SampleClass()

    def test_add_positive_numbers(self):
        self.assertEqual(self.sample.add(2, 3), 5)

    def test_add_negative_numbers(self):
        self.assertEqual(self.sample.add(-1, -1), -2)

    def test_add_zero(self):
        self.assertEqual(self.sample.add(0, 0), 0)

if __name__ == '__main__':
    unittest.main()
