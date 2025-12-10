import unittest
import numpy as np

from evaluation.image_rasterizer import ImageProcessor, ImageRasterization
class TestImageProcessor(unittest.TestCase):
    def test_init(self):
        arr = np.zeros((10, 10), dtype=np.uint8)
        processor = ImageProcessor(arr)
        self.assertEqual(processor.size, (10, 10))
        self.assertEqual(processor.width, 10)
        self.assertEqual(processor.height, 10)

    def test_invalid_tab(self):
        with self.assertRaises(TypeError):
            ImageProcessor("not a numpy array")

    def test_image_loader(self):
        arr = np.zeros((10, 10), dtype=np.uint8)
        processor = ImageProcessor(arr)
        processor.image_loader("saved_image.png")  # Ensure you provide a valid image for testing.
        self.assertEqual(processor.tab.dtype, np.uint8)

    def test_image_to_blackwhite(self):
        processor = ImageProcessor(tab=np.array([[0, 2], [3, 0]], dtype=np.uint8))
        processor.image_to_blackwhite()
        expected = np.array([[0, 255], [255, 0]], dtype=np.uint8)
        self.assertTrue(np.array_equal(processor.tab, expected))

class TestImageRasterization(unittest.TestCase):
    def test_new_points(self):
        raster = ImageRasterization((0, 0, 10, 10), width=11, height=11)
        px, py = raster.new_points(5, 5)
        self.assertEqual((px, py), (5, 5))

    def test_points_to_image(self):
        raster = ImageRasterization((0, 0, 10, 10), width=11, height=11)
        points = [(0, 0), (10, 10), (5, 5)]
        img = raster.points_to_image(points, mode="blackwhite")
        self.assertEqual(img[5, 5], 255)



if __name__ == "__main__":
    unittest.main()