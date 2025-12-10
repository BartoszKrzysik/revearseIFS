from PIL import Image
import numpy as np
import os
import copy


class ImageProcessor:
    """
    Class to handle image processing. Contains methods for loading, saving, and manipulating images.

    Attributes:
        tab    (np.ndarray): Array of pixel values in scale 0-255.
        size   (tuple): Size of the image in (height, width).
        width  (int): Width of the image.
        height (int): Height of the image.
    """

    def __init__(self, tab: np.ndarray[int], size=None, width=None, height=None ) -> None:
        if not isinstance(tab, np.ndarray):
            raise TypeError("tab must be a numpy array")
        if tab.dtype != np.uint8:
            raise ValueError("Array must be dtype(np.uint8)")
        self.tab = tab

        if size is not None:
            if (
                isinstance(size, tuple)
                and len(size) == 2
                and all(isinstance(dim, int) for dim in size)
            ):
                self.size = size
                self.height, self.width = size
            else:
                raise ValueError("size must be a tuple of two int")
        elif width is not None and height is not None:
            if isinstance(width, int) and isinstance(height, int):
                self.width = width
                self.height = height
                self.size = (height, width)
            else:
                raise ValueError("width and height must be int")

        else:
            self.height, self.width = tab.shape
            self.size = (self.height, self.width)

    def __gen__(self) -> Image:
        if self.tab is None:
            raise ValueError("self.tab is None")
        return Image.fromarray(self.tab)

    def __ext__(self, extension: str) -> None:
        exts = Image.registered_extensions()
        supported_extensions = {ex for ex, f in exts.items() if f in Image.SAVE}
        extension = extension.lower()
        if not extension.startswith("."):
            extension = "." + extension
        if extension not in supported_extensions:
            raise ValueError(
                f"{extension} is not supported. If you want to check supported extensions use {self}.supported_extensions()"
            )

    def new_tab(self, tab: np.ndarray[int]) -> None:
        """Modify tab
        Parameters
            tab as instance NumPy array with dtype(np.uint8)
        Return
            None
        """
        if not isinstance(tab, np.ndarray):
            raise TypeError("tab must be np.ndarray")
        if tab.dtype != np.uint8:
            raise ValueError("Array must be dtype(np.uint8)")
        self.tab = tab
        self.size = tab.shape
        self.width = self.size[1]
        self.height = self.size[0]

    def image_loader(self, filepath: str) -> None:
        """
        Load an image from a file and store it in the ImageProcessor object.

        Parameters:
            filepath (str): Path to the image file.

        Returns:
            None
        """
        if not os.path.isfile(filepath):
            raise FileNotFoundError(f"{filepath} does not exist")
        image = Image.open(filepath).convert("L")  #konwersja do skali szarości
        self.size = image.size
        self.width = image.width
        self.height = image.height
        self.tab = np.array(image, dtype=np.uint8)

    @staticmethod
    def validate_name(filename: str) -> None:
        """
        Validate the provided filename against platform-specific rules.

        On POSIX systems, checks if the filename contains forbidden characters like '/'.
        On Windows systems, validates against forbidden characters and reserved names
        like 'CON', 'PRN', etc.

        Parameters:
            filename (str): The filename to validate.
        """
        if os.name == "posix":
            if "/" in filename:
                raise ValueError(f"{filename} contains forbidden characters")
        elif os.name == "nt":
            forbidden_chars = ["<", ">", ":", '"', "/", "\\", "|", "?", "*"]
            if any(char in filename for char in forbidden_chars):
                raise ValueError(f"{filename} contains forbidden characters")
            reserved_names = [
                "CON",
                "PRN",
                "AUX",
                "NUL",
                "COM1",
                "LPT1",
                "NUL",
                "CLOCK$",
                "CONFIG$",
                "AUTOEXEC",
            ]
            if filename.upper() in reserved_names:
                raise ValueError(f"{filename} is a reserved name")

    def image_save(
        self, extension: str, /, filename: str = "IFS", filepath: str = None
    ) -> None:
        """
        Save the current image to a file.

        Parameters:
            extension (str): The file extension (e.g., '.png', '.jpg').
            filename  (str, optional): The name of the file (without extension). Default is "IFS".
            filepath  (str, optional): The path where the file will be saved. Default is the current working directory.

        Returns:
            None
        """
        self.__ext__(extension)
        if filepath is None:
            filepath = os.getcwd()
        elif not os.path.isdir(filepath):
            raise ValueError(f"{filepath} is invalid")

        if not isinstance(filename, str):
            raise TypeError("File name must be str")
        elif len(filename) > 255:
            raise ValueError("Filename is too long")

        self.validate_name(filename)
        image = self.__gen__()
        image.save(os.path.join(filepath, f"{filename}{extension}"))

    def image_to_blackwhite(self) -> None:
        """
        Converts the image to black and white, where values are clipped to 0 or 255.

        Returns:
            None
        """
        self.tab = np.clip(self.tab, 0, 1) * 255

    @property
    def copy(self) -> "ImageProcessor":
        """Create a deep copy of the current ImageProcessor object"""
        return copy.deepcopy(self)

    @staticmethod
    def supported_extension() -> None:
        """
        Print the list of supported image extensions.

        Returns:
            None
        """
        exts = Image.registered_extensions()
        print(*[ex for ex, f in exts.items() if f in Image.SAVE], sep="\n")


class ImageRasterization:
    """Class contains:
    xmin, xmax, ymin, ymax = points range
    width, height          = matrix range
    """

    def __init__(self, bounds: tuple[int], width: int = 128, height: int = 128) -> None:
        if not isinstance(bounds, tuple):
            raise TypeError("bounds must be tuple")
        if len(bounds) != 4:
            raise ValueError("bounds must be tuple with 4 elements")
        self.xmin, self.ymin, self.xmax, self.ymax = bounds
        self.width = width
        self.height = height

    def new_points(self, x: float, y: float) -> tuple[int, int]:
        """
        Convert real-world coordinates (x, y) to pixel coordinates (px, py).

        The conversion is based on the defined bounds of the image and its resolution (width, height).

        Parameters:
            x (float): X-coordinate in real-world space.
            y (float): Y-coordinate in real-world space.

        Returns:
            tuple[int, int]: Pixel coordinates corresponding to the input (x, y).

        Raises:
            ValueError: If x or y are outside the defined bounds.
        """
        px: int = round((x - self.xmin) / (self.xmax - self.xmin) * (self.width - 1))
        py: int = round((y - self.ymin) / (self.ymax - self.ymin) * (self.height - 1))
        return px, py

    def points_to_image( self, points: list[tuple[float]], mode: str = "binary") -> np.ndarray[int]:
        """Converts a list of points (x, y) into a 2D binary or grayscale image matrix.

        Parameters:
            points (list of tuple): A list of points where each point is a tuple (x, y).
            mode (str): The mode of the image. It can be one of the following:
                - 'greyscale', 'grayscale', 'l' for a grayscale image.
                - 'blackwhite', 'binary', 'monochrome' for a binary (black and white) image.
                Default is 'binary'.

        Returns:
            np.ndarray: A 2D NumPy array representing the rasterized image.
        """
        modes = ["greyscale", "grayscale", "l", "blackwhite", "binary", "monochrome"]
        if mode not in modes or mode.lower() not in modes:
            raise ValueError(
                f"{mode} is not supported. If you want to check supported modes use {self}.modes()"
            )
        if not (
            isinstance(points, list)
            and all(isinstance(x, tuple) for x in points)
            and all(len(x) == 2 for x in points)
            and all(isinstance(dim, (float, int)) for point in points for dim in point)
        ):
            raise ValueError("points must be a list of tuples with two elements (x, y)")
        raster = np.zeros((self.height, self.width), dtype=np.uint8)
        if len(points) == 0:
            return raster
        if mode in ["greyscale", "grayscale", "l"] or mode.lower() in [
            "greyscale",
            "grayscale",
            "l",
        ]:
            raster = np.zeros((self.height, self.width), dtype=np.uint8)
            for x, y in points:
                px, py = self.new_points(x, y)
                raster[py, px] += 1

            max_value = np.max(raster)
            raster = np.clip(raster * 255 / max_value, 0, 255).astype(np.uint8)
            return raster
        else:
            for x, y in points:
                px, py = self.new_points(x, y)
                raster[py, px] = 255
            return raster

    @property
    def copy(self) -> "ImageRasterization":
        """Create a deep copy of the current ImageRasterization object"""
        return copy.deepcopy(self)

    @staticmethod
    def modes() -> None:
        """Print list of supported modes"""
        print(
            f"Greyscale: {', '.join(['greyscale', 'grayscale', 'l'])}\nBlackwhite: {', '.join(['blackwhite', 'binary', 'monochrome'])}"
        )