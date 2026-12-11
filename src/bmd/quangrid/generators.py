from typing import Dict, List, Tuple, Any
import numpy as np

from .configs.image_properties_configs import Property_Range, ImageProperties


class DataGenerator:
    def __init__(
        self,
        matrix_size: int,
        shape_pool: Dict[int, List[List[int]]],
        num_samples: int,
        min_shapes: int = 1,
        max_shapes: int = 5,
        image_properties: ImageProperties = ImageProperties(),
        cache_size: int = 1000,  # Number of samples to keep in memory
        seed: int = None  # Add seed parameter
    ):
        self.matrix_size = matrix_size
        self.shape_pool = shape_pool
        self.num_samples = num_samples
        self.min_shapes = min_shapes
        self.max_shapes = max_shapes
        self.cache_size = cache_size

        if isinstance(image_properties, dict):
            self.image_properties = ImageProperties(**image_properties)
        else:
            self.image_properties = image_properties


        if seed is not None:
            self.rng = np.random.default_rng(seed)  # local, isolated random generator
        else:
            self.rng = np.random.default_rng()

    ####################################################################################
    # Image generation functions
    ####################################################################################


    def __generate_random_lines_matrix(
        self,
        matrix: np.ndarray,
        matrix_size: int,
        num_lines_range: Property_Range,
        min_line_length_factor: float,
        line_intensity: float,
        max_attempts_per_line: int = 10,
    ) -> np.ndarray:
        """
        Generate a matrix with random lines that have a minimum length constraint.
        
        Args:
            matrix_size (int): Size of the square matrix (default: 32)
            num_lines_range (Tuple[int, int]): Range for random number of lines (min, max)
            min_line_length_factor (float): Minimum line length as a factor of matrix_size (default: 0.5 for half)
            line_intensity (float): Intensity value for line pixels (default: 0.5)
            max_attempts_per_line (int): Maximum attempts to adjust starting position for each line
            seed (Optional[int]): Random seed for reproducibility
        
        Returns:
            np.ndarray: Matrix with random lines
        """

        def calculate_max_length(
            start_x: int, start_y: int,
            dx: int, dy: int,
            matrix_size: int
        ) -> int:
            """Calculate maximum possible line length from starting position in given direction."""
            if dx == 0:  # Horizontal line
                return matrix_size - start_y if dy > 0 else start_y + 1
            elif dy == 0:  # Vertical line
                return matrix_size - start_x if dx > 0 else start_x + 1
            else:  # Diagonal line
                return min(
                    matrix_size - start_x if dx > 0 else start_x + 1,
                    matrix_size - start_y if dy > 0 else start_y + 1
                )


        def adjust_starting_position(
            dx: int, dy: int,
            matrix_size: int,
            min_line_length: int,
            max_attempts: int
        ) -> Tuple[int, int, int]:
            """Adjust starting position to accommodate minimum line length."""
            attempts = 0
            
            while attempts < max_attempts:
                # Recalculate starting position to allow for minimum length
                if dx == 0:  # Horizontal line
                    if dy > 0:
                        start_x = self.rng.integers(0, matrix_size - 1)
                        start_y = self.rng.integers(0, max(0, matrix_size - min_line_length))
                    else:
                        start_x = self.rng.integers(0, matrix_size - 1)
                        start_y = self.rng.integers(min_line_length - 1, matrix_size - 1)
                elif dy == 0:  # Vertical line
                    if dx > 0:
                        start_x = self.rng.integers(0, max(0, matrix_size - min_line_length))
                        start_y = self.rng.integers(0, matrix_size - 1)
                    else:
                        start_x = self.rng.integers(min_line_length - 1, matrix_size - 1)
                        start_y = self.rng.integers(0, matrix_size - 1)
                else:  # Diagonal line
                    if dx > 0:
                        start_x = self.rng.integers(0, max(0, matrix_size - min_line_length))
                    else:
                        start_x = self.rng.integers(min_line_length - 1, matrix_size - 1)
                    
                    if dy > 0:
                        start_y = self.rng.integers(0, max(0, matrix_size - min_line_length))
                    else:
                        start_y = self.rng.integers(min_line_length - 1, matrix_size - 1)
                
                # Recalculate max possible length
                max_possible_length = calculate_max_length(start_x, start_y, dx, dy, matrix_size)
                
                if max_possible_length >= min_line_length:
                    return start_x, start_y, max_possible_length
                
                attempts += 1
            
            # Return invalid values if adjustment failed
            return 0, 0, 0


        def draw_line(
            matrix: np.ndarray,
            start_x: int, start_y: int,
            dx: int, dy: int, 
            line_length: int,
            intensity: float,
            matrix_size: int
        ) -> None:
            """Draw a line in the matrix."""
            for i in range(line_length):
                x = start_x + i * dx
                y = start_y + i * dy
                
                # Check bounds (should be satisfied by our calculations)
                if 0 <= x < matrix_size and 0 <= y < matrix_size:
                    matrix[x, y] = intensity
                else:
                    break

        # Calculate minimum line length
        min_line_length = int(matrix_size * min_line_length_factor)
        
        # Random number of lines
        num_lines = self.rng.integers(num_lines_range.min, num_lines_range.max+1)
        
        # 8 possible directions (including diagonals)
        directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
        
        for _ in range(num_lines):
            # Random starting position
            start_x = self.rng.integers(0, matrix_size - 1)
            start_y = self.rng.integers(0, matrix_size - 1)
            
            # Random direction
            dx, dy = self.rng.choice(directions)
            
            # Skip invalid direction (shouldn't happen with our directions list)
            if dx == 0 and dy == 0:
                continue
            
            # Calculate maximum possible length in the chosen direction
            max_possible_length = calculate_max_length(start_x, start_y, dx, dy, matrix_size)
            
            # Ensure minimum length constraint can be satisfied
            if max_possible_length <= min_line_length:
                # Try to adjust starting position to accommodate minimum length
                start_x, start_y, max_possible_length = adjust_starting_position(
                    dx, dy, matrix_size, min_line_length, max_attempts_per_line
                )
                
                # If still can't satisfy minimum length, skip this line
                if max_possible_length <= min_line_length:
                    continue
            
            # Random length between minimum and maximum possible
            line_length = self.rng.integers(min_line_length, max_possible_length)
            
            # Draw the line
            draw_line(matrix, start_x, start_y, dx, dy, line_length, line_intensity, matrix_size)
        
        return matrix


    def __rotate_shape(self, shape: list, p: float = 0.5):
        # if random.random() < p: # MARK: change to use local random generator
        if self.rng.random() < p:
            return list(zip(*shape[::-1]))
        return shape

    def __flip_shape_horizontal(self, shape: list, p: float = 0.5):
        # if random.random() < p: # MARK: change to use local random generator
        if self.rng.random() < p:
            return [row[::-1] for row in shape]
        return shape

    def __is_valid_placement(self, matrix: np.ndarray, shape: List[List[int]], pos_x: int, pos_y: int, min_distance: int, threshold: float = 0.5) -> bool:
        """
        Check if a shape can be placed at the specified position.
        """
        shape_height = len(shape)
        shape_width = len(shape[0])
        matrix_size = matrix.shape[0]
        
        # Check if shape fits within matrix bounds
        if pos_x + shape_height > matrix_size or pos_y + shape_width > matrix_size:
            return False
        
        # Define the region to check (including minimum distance)
        check_start_x = max(0, pos_x - min_distance)
        check_start_y = max(0, pos_y - min_distance)
        check_end_x = min(matrix_size, pos_x + shape_height + min_distance)
        check_end_y = min(matrix_size, pos_y + shape_width + min_distance)
        
        # Check if the region is clear (use threshold for float noise)
        check_region = matrix[check_start_x:check_end_x, check_start_y:check_end_y]
        if np.any(check_region >= threshold):
            return False
        
        return True

    def __place_shape(self, matrix: np.ndarray, shape: List[List[int]], pos_x: int, pos_y: int) -> None:
        """
        Place a shape in the matrix at the specified position.
        """
        shape_height = len(shape)
        shape_width = len(shape[0])
        
        for i in range(shape_height):
            for j in range(shape_width):
                if shape[i][j] != 0:  # Only place non-zero elements
                    matrix[pos_x + i, pos_y + j] = max(matrix[pos_x + i, pos_y + j], float(shape[i][j]))

    def __generate_data_point(self, num_shapes: int = None) -> Dict[str, Any]:
        
        if num_shapes is None:
            num_shapes = self.rng.integers(self.min_shapes, self.max_shapes + 1)  # Use local random generator
        
        # Generate binary image
        total_activation = self.image_properties.total_activation
        if self.image_properties.total_activation is not None:
            # Retry until the image falls inside the total activation band.
            # `requested_num_shapes` is held fixed so that a retry always asks for the
            # originally sampled count. Passing the returned `num_shapes` back in would
            # let the target ratchet downwards whenever an attempt placed fewer shapes
            # than requested.
            requested_num_shapes = num_shapes
            matrix, num_shapes = self.generate_binary_image(num_shapes=requested_num_shapes, image_properties=self.image_properties)
            attempts = 0
            while (np.sum(matrix) < total_activation.min or np.sum(matrix) > total_activation.max) and attempts < 100:
                matrix, num_shapes = self.generate_binary_image(num_shapes=requested_num_shapes, image_properties=self.image_properties)
                attempts += 1
        else:
            matrix, num_shapes = self.generate_binary_image(num_shapes=num_shapes, image_properties=self.image_properties)

        # Generate image stats
        # stats = generate_image_stats(matrix)
        stats = {}

        return {'image': matrix, 'num_shapes': num_shapes, 'stats': stats}

    def generate_binary_image(
        self, 
        num_shapes: int,
        image_properties: ImageProperties,
        max_attempts: int = 1000,
    ) -> Tuple[np.ndarray, int]:
        """
        Generate a binary image with randomly placed shapes.
        
        Args:
            num_shapes: Number of shapes to place
            shape_pool: Dictionary of available shapes
            min_distance: Minimum distance between shapes
            max_attempts: Maximum attempts to place all shapes
            rotation_prob: Probability of rotating a shape
            flip_prob: Probability of flipping a shape
        
        Returns:
            Tuple containing:
            - The generated binary image
            - Number of successfully placed shapes
        """
        # Input validation
        if self.matrix_size < 3:
            raise ValueError("Matrix size must be at least 3")
        if num_shapes < 1:
            raise ValueError("Number of shapes must be at least 1")
        if not self.shape_pool:
            raise ValueError("Shape pool cannot be empty")
        
        # Initialize empty matrix
        matrix = np.zeros((self.matrix_size, self.matrix_size), dtype=float)


        if image_properties.occlusions and self.rng.random() < image_properties.occlusions.occlusion_probability: 
            matrix = self.__generate_random_lines_matrix(
                matrix,
                matrix_size=self.matrix_size,
                num_lines_range=image_properties.occlusions.occlusion_size,  # Random number of lines
                min_line_length_factor=image_properties.occlusions.min_line_length_factor,
                line_intensity=image_properties.occlusions.line_intensity,
                max_attempts_per_line=10,  # Maximum attempts to adjust starting position
            )

        # adding background noise
        if self.rng.random() < image_properties.background_properties.noise_probability: 
            noise = self.rng.uniform(
                low=image_properties.background_properties.noise.min,
                high=image_properties.background_properties.noise.max,
                size=(self.matrix_size, self.matrix_size)
            )
            matrix += noise * image_properties.background_properties.noise_probability

        shapes_placed = 0
        total_attempts = 0
        
        while shapes_placed < num_shapes and total_attempts < max_attempts:
            # Select random shape
            # shape_id = random.choice(list(self.shape_pool.keys())) # MARK: change to use local random generator
            shape_id = self.rng.choice(list(self.shape_pool.keys()))

            shape = self.shape_pool[shape_id]
            
            # Apply transformations
            shape = self.__rotate_shape(
                shape,
                image_properties.shapes_properties.rotation_probability
            )
            shape = self.__flip_shape_horizontal(
                shape,
                image_properties.shapes_properties.flip_probability
            )
            
            # Apply intensity if specified
            if self.rng.random() < image_properties.shapes_properties.intensity_probability:
                # generate a random intensity value between image_properties.shapes_properties.intensity.min and image_properties.shapes_properties.intensity.max
                intensity = self.rng.uniform(
                    low=image_properties.shapes_properties.intensity.min,
                    high=image_properties.shapes_properties.intensity.max
                )
                shape = [[intensity * pixel for pixel in row] for row in shape]

            # Convert shape to list if it's not already
            shape = [list(row) for row in shape]
            
            # Get shape dimensions
            shape_height = len(shape)
            shape_width = len(shape[0])
            
            # Try to place the shape
            for _ in range(50):  # Local attempts for each shape
                pos_x = self.rng.integers(0, self.matrix_size - shape_height + 1)
                pos_y = self.rng.integers(0, self.matrix_size - shape_width + 1)
                
                if self.__is_valid_placement(
                    matrix,
                    shape,
                    pos_x,
                    pos_y,
                    image_properties.shapes_properties.min_distance,
                    threshold=0.5 if not image_properties.occlusions else image_properties.occlusions.line_intensity + 0.0001  # Use a threshold of 0.5 for noise, 0.0 for occlusions
                ):
                    self.__place_shape(matrix, shape, pos_x, pos_y)
                    shapes_placed += 1
                    break
                
                total_attempts += 1
                if total_attempts >= max_attempts:
                    break
        
        return matrix, shapes_placed

    def generate_background_image(
        self,
        image_properties: ImageProperties,
    ) -> Tuple[np.ndarray, int]:
        """
        Generate an image with only background properties (noise, occlusions) and no shapes.
        Useful for showcasing individual image properties in isolation.

        Args:
            image_properties: ImageProperties configuration controlling noise and occlusions.

        Returns:
            Tuple containing:
            - The generated background image (no shapes placed)
            - 0 (number of shapes placed)
        """
        if self.matrix_size < 3:
            raise ValueError("Matrix size must be at least 3")

        matrix = np.zeros((self.matrix_size, self.matrix_size), dtype=float)

        # Apply occlusions if configured
        if image_properties.occlusions and self.rng.random() < image_properties.occlusions.occlusion_probability:
            matrix = self.__generate_random_lines_matrix(
                matrix,
                matrix_size=self.matrix_size,
                num_lines_range=image_properties.occlusions.occlusion_size,
                min_line_length_factor=image_properties.occlusions.min_line_length_factor,
                line_intensity=image_properties.occlusions.line_intensity,
                max_attempts_per_line=10,
            )

        # Apply background noise if configured
        if self.rng.random() < image_properties.background_properties.noise_probability:
            noise = self.rng.uniform(
                low=image_properties.background_properties.noise.min,
                high=image_properties.background_properties.noise.max,
                size=(self.matrix_size, self.matrix_size)
            )
            matrix += noise * image_properties.background_properties.noise_probability

        return matrix, 0

    def generate_data(self, num_samples: int = None, verbose: bool = False) -> List[Dict[str, Any]]:
        # Initialize cache
        self.data = {}
        sample_index = 0

        if verbose:
            print("=" * 50)
            print(f"Generating samples with shapes ranging from {self.min_shapes} to {self.max_shapes}...")

        if num_samples is None:
            num_samples = self.num_samples

        # num_samples = min(self.cache_size, self.num_samples)
        num_samples_per_target = np.floor(num_samples / (self.max_shapes - self.min_shapes + 1)).astype(int)

        for i in range(self.min_shapes, self.max_shapes + 1):
            if verbose:
                print(f'T {i}: {num_samples_per_target}', end=', ')
            for j in range(num_samples_per_target):
                self.data[sample_index] = self.__generate_data_point(num_shapes=i)
                sample_index += 1
        if verbose:
            print(f'\nGenerated {len(self.data)} samples.')
            print("=" * 50)

        return self.data



