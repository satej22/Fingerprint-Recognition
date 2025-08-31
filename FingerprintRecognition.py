import math
import os
import shutil
import time
from functools import wraps

import scipy
import torch.nn as nn

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch
import torch.nn as nn

import time

from PIL import Image
import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import argparse
import cv2
import numpy as np
import cv2 as cv
from skimage.morphology import skeletonize as skelt
from skimage.morphology import thin

import json
import numpy as np
import pandas as pd
import random


def execution_timer(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()  # Record the start time
        result = func(*args, **kwargs)  # Call the original function
        end_time = time.time()  # Record the end time
        execution_time = end_time - start_time
        print(f"Function '{func.__name__}' executed in {execution_time:.4f} seconds")
        return result

    return wrapper


class FingerpintRecognition:
    class STN(nn.Module):
        def __init__(self):
            super().__init__()
            # Localization network:
            # The network now includes two pooling operations so that for an input image of size 480x480,
            # the feature map size after the convolutions and pooling becomes 116x116.
            self.localization = nn.Sequential(
                nn.Conv2d(1, 8, kernel_size=7),  # Output: (8, 474, 474)
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, stride=2),  # Output: (8, 237, 237)
                nn.Conv2d(8, 10, kernel_size=5),  # Output: (10, 233, 233)
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, stride=2)  # Output: (10, 116, 116)
            )
            # Fully connected layers to regress the 2x3 affine transformation parameters.
            # The input dimension is 10 * 116 * 116.
            self.fc_loc = nn.Sequential(
                nn.Linear(10 * 116 * 116, 32),
                nn.ReLU(inplace=True),
                nn.Linear(32, 6)
            )
            # Initialize the weights and biases for the final FC layer to produce the identity transform.
            self.fc_loc[2].weight.data.zero_()
            self.fc_loc[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

        def forward(self, x):
            # Forward pass through the localization network.
            xs = self.localization(x)
            xs = xs.view(-1, 10 * 116 * 116)
            theta = self.fc_loc(xs).view(-1, 2, 3)
            # Generate a grid to sample the input image and produce a transformed output.
            grid = F.affine_grid(theta, x.size(), align_corners=False)
            x = F.grid_sample(x, grid, align_corners=False)
            return x

    def __init__(self, dataset_path=None):

        self.dataset_path = dataset_path
        self.local_basedir = "Local"
        self.directories = ["original_dataset", "grey_scale_dataset", "normalized_dataset",
                            "segmented_dataset", "transformed_dataset", "log_dataset", "orientation_field",
                            "binary_image", "gabor_image", "thined_image", "munitia_points_image",
                            "database_munitia_points_core_as_origin"]
        self.directories = [os.path.join(self.local_basedir, a) for a in self.directories]

    def getLocalDir(self):
        return self.local_basedir

    def setDataset(self, datasetPath):
        self.dataset_path = datasetPath

    def preprocess(self):
        pre = self.DatasetPreprocessing(self.dataset_path)
        pre.segmentation_directory(self.directories[0], self.directories[3])
        pre.convert_dataset_to_grayscale(self.directories[3], self.directories[1])
        pre.enhancement_directory(self.directories[3], self.directories[2])

    @execution_timer
    def transform_image_directory(self, src_folder=None, dest_folder=None, force=True):
        if src_folder is None:
            src_folder = self.directories[2]
        if dest_folder is None:
            dest_folder = self.directories[4]

        for file in os.listdir(src_folder):

            src_path = os.path.join(src_folder, file)
            dest_path = os.path.join(dest_folder, file)

            if not os.path.isfile(dest_path) or force:
                image = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
                if image is not None:
                    ret_image = self.transform(image)
                    ret_image.save(dest_path)
                else:
                    print(f"Warning: Could not read {src_path} as an image.")

    def transform(self, image):
        image = Image.fromarray(image)

        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((480, 480)),
            transforms.ToTensor()  # Scales pixel values to [0, 1]
        ])

        # Transformation to convert tensor back to a PIL image.
        to_pil = transforms.ToPILImage()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Instantiate the STN model and set it to evaluation mode.
        stn = self.STN().to(device)
        stn.eval()
        with torch.no_grad():
            try:
                input_tensor = transform(image)
                # Add a batch dimension so the input has shape (1, 1, 480, 480).
                input_tensor = input_tensor.unsqueeze(0).to(device)

                # Pass the image through the STN.
                output_tensor = stn(input_tensor)

                # Convert the output tensor back to a PIL image.
                output_image = to_pil(output_tensor.squeeze(0).cpu())

                return output_image

            except Exception as e:
                print(f"Error processing : {e}")

    @execution_timer
    def orientation_field_image_directory(self, src_folder=None, dest_folder=None, force=True):
        if src_folder is None:
            src_folder = self.directories[4]
        if dest_folder is None:
            dest_folder = self.directories[6]

        for file in os.listdir(src_folder):

            src_path = os.path.join(src_folder, file)
            dest_path = os.path.join(dest_folder, file)

            if not os.path.isfile(dest_path) or force:
                image = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
                if image is not None:
                    ret_image = self.orientation_field(image)
                    cv2.imwrite(dest_path, ret_image)
                else:
                    print(f"Warning: Could not read {src_path} as an image.")

    def normalise(self, img):
        return (img - np.mean(img)) / (np.std(img))

    def create_segmented_and_variance_images(self, im, w, threshold=.2):
        """
        Returns mask identifying the ROI. Calculates the standard deviation in each image block and threshold the ROI
        It also normalises the intesity values of
        the image so that the ridge regions have zero mean, unit standard
        deviation.
        :param im: Image
        :param w: size of the block
        :param threshold: std threshold
        :return: segmented_image
        """
        (y, x) = im.shape
        threshold = np.std(im) * threshold

        image_variance = np.zeros(im.shape)
        segmented_image = im.copy()
        mask = np.ones_like(im)

        for i in range(0, x, w):
            for j in range(0, y, w):
                box = [i, j, min(i + w, x), min(j + w, y)]
                block_stddev = np.std(im[box[1]:box[3], box[0]:box[2]])
                image_variance[box[1]:box[3], box[0]:box[2]] = block_stddev

        # apply threshold
        mask[image_variance < threshold] = 0

        # smooth mask with a open/close morphological filter
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w * 2, w * 2))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # normalize segmented image
        segmented_image *= mask
        im = self.normalise(im)
        mean_val = np.mean(im[mask == 0])
        std_val = np.std(im[mask == 0])
        norm_img = (im - mean_val) / (std_val)

        return segmented_image, norm_img, mask

    def orientation_field(self, image):
        block_size = 16

        mask = np.ones_like(image)

        # # orientations
        angles = self.calculate_angles(image, W=block_size, smoth=False)
        orientation_img = self.visualize_angles(image, mask, angles, W=block_size)

        return orientation_img

    def gabor_filter(self, im, orient, freq, kx=0.65, ky=0.65):
        """
        Gabor filter is a linear filter used for edge detection. Gabor filter can be viewed as a sinusoidal plane of
        particular frequency and orientation, modulated by a Gaussian envelope.
        :param im:
        :param orient:
        :param freq:
        :param kx:
        :param ky:
        :return:
        """
        angleInc = 3
        im = np.double(im)
        rows, cols = im.shape
        return_img = np.zeros((rows, cols))

        # Round the array of frequencies to the nearest 0.01 to reduce the
        # number of distinct frequencies we have to deal with.
        freq_1d = freq.flatten()
        frequency_ind = np.array(np.where(freq_1d > 0))
        non_zero_elems_in_freq = freq_1d[frequency_ind]
        non_zero_elems_in_freq = np.double(np.round((non_zero_elems_in_freq * 100))) / 100
        unfreq = np.unique(non_zero_elems_in_freq)

        # Generate filters corresponding to these distinct frequencies and
        # orientations in 'angleInc' increments.
        sigma_x = 1 / unfreq * kx
        sigma_y = 1 / unfreq * ky
        block_size = np.round(3 * np.max([sigma_x, sigma_y]))

        block_size = int(block_size)

        array = np.linspace(-block_size, block_size, (2 * block_size + 1))
        x, y = np.meshgrid(array, array)

        # gabor filter equation
        reffilter = np.exp(
            -(((np.power(x, 2)) / (sigma_x * sigma_x) + (np.power(y, 2)) / (sigma_y * sigma_y)))) * np.cos(
            2 * np.pi * unfreq[0] * x)
        filt_rows, filt_cols = reffilter.shape
        gabor_filter = np.array(np.zeros((180 // angleInc, filt_rows, filt_cols)))

        # Generate rotated versions of the filter.
        for degree in range(0, 180 // angleInc):
            rot_filt = scipy.ndimage.rotate(reffilter, -(degree * angleInc + 90), reshape=False)
            gabor_filter[degree] = rot_filt

        # Convert orientation matrix values from radians to an index value that corresponds to round(degrees/angleInc)
        maxorientindex = np.round(180 / angleInc)
        orientindex = np.round(orient / np.pi * 180 / angleInc)
        for i in range(0, rows // 16):
            for j in range(0, cols // 16):
                if (orientindex[i][j] < 1):
                    orientindex[i][j] = orientindex[i][j] + maxorientindex
                if (orientindex[i][j] > maxorientindex):
                    orientindex[i][j] = orientindex[i][j] - maxorientindex

        # Find indices of matrix points greater than maxsze from the image boundary
        block_size = int(block_size)
        valid_row, valid_col = np.where(freq > 0)
        finalind = \
            np.where((valid_row > block_size) & (valid_row < rows - block_size) & (valid_col > block_size) & (
                    valid_col < cols - block_size))

        for k in range(0, np.shape(finalind)[1]):
            r = valid_row[finalind[0][k]];
            c = valid_col[finalind[0][k]]
            img_block = im[r - block_size:r + block_size + 1][:, c - block_size:c + block_size + 1]
            return_img[r][c] = np.sum(img_block * gabor_filter[int(orientindex[r // 16][c // 16]) - 1])

        gabor_img = 255 - np.array((return_img < 0) * 255).astype(np.uint8)

        return gabor_img

    def minutia_extraction(self):
        pass

    def match_corepoints(self, image_path, json_database_file_path):
        return self.CHECK_FINGERPRINT(image_path, json_database_file_path)

    def distance(self, p1, p2):
        return math.sqrt(abs(p1[0] - p2[0]) ** 2 + abs(p1[0] - p2[0]) ** 2)

    def save_munitia_points_in_database(self):
        src_folder = self.directories[9]
        dest_folder = self.directories[11]

        for file in os.listdir(src_folder):

            src_path = os.path.join(src_folder, file)
            dest_path = os.path.join(dest_folder, file.split(".")[0] + ".json")

            image = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
            if image is not None:
                self.SAVE_DATA(image, dest_path)
                # cv2.imwrite(dest_path, ret_image)
            else:
                print(f"Warning: Could not read {src_path} as an image.")

    def save_data(self, distance_vector, core_point, munitia_points, output_file):
        # Prepare the data dictionary
        data = {
            "distance_vector_core_as_origin": distance_vector,
            "core_point": list(core_point),
            "munitia_points": list(munitia_points)
        }

        with open(output_file, "w") as json_file:
            json.dump(data, json_file, indent=4)

    def load_data(self, input_file):
        with open(input_file, "r") as json_file:
            data = json.load(json_file)
        return data

    def minutiae_at(self, pixels, i, j, kernel_size):
        """
        Uses the crossing number method (see https://airccj.org/CSCP/vol7/csit76809.pdf pg93)
        to decide whether a ridge pixel (value 1) is an ending or bifurcation.
        """
        # Check only if the center pixel is a ridge pixel
        if pixels[i][j] == 1:
            if kernel_size == 3:
                # define 3x3 neighborhood (cycling to first element at the end)
                cells = [(-1, -1), (-1, 0), (-1, 1),  # p1 p2 p3
                         (0, 1), (1, 1), (1, 0),  # p8    p4
                         (1, -1), (0, -1), (-1, -1)]  # p7 p6 p5
            else:
                # define larger neighborhood for kernel_size != 3
                cells = [(-2, -2), (-2, -1), (-2, 0), (-2, 1), (-2, 2),
                         (-1, 2), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0),
                         (2, -1), (2, -2), (1, -2), (0, -2), (-1, -2), (-2, -2)]

            # retrieve the values in the neighborhood
            values = [pixels[i + l][j + k] for k, l in cells]

            # count the number of 0->1 transitions along the boundary
            crossings = 0
            for k in range(len(values) - 1):
                crossings += abs(values[k] - values[k + 1])
            crossings //= 2

            # 1 crossing means a ridge ending; 3 crossings means a bifurcation
            if crossings == 1:
                return "ending"
            if crossings == 3:
                return "bifurcation"

        return "none"

    def calculate_minutiaes(self, im, kernel_size=3, orientation_block_size=None):
        """
        Calculates the minutiae (ridge endings and bifurcations) of the input image.
        Additionally, if orientation_block_size is provided, the orientation field is computed
        and an orientation arrow is drawn at each detected minutia point.
        """
        # Create a binary image where pixels < 10 are set to 1 (ridges)
        binary_image = np.zeros_like(im)
        binary_image[im < 10] = 1
        binary_image = binary_image.astype(np.int8)

        (h, w) = im.shape
        # Convert the grayscale image to a color image for visualization
        result = cv.cvtColor(im, cv.COLOR_GRAY2RGB)
        colors = {"ending": (150, 0, 0), "bifurcation": (0, 150, 0)}

        # If orientation_block_size is given, compute the orientation field.
        # The orientation field is computed over blocks of size orientation_block_size.
        if orientation_block_size is not None:
            orientation_field = self.calculate_angles(im, orientation_block_size, smoth=False)
        else:
            orientation_field = None

        # Loop over the image such that the kernel fits in the image.
        for i in range(1, w - kernel_size // 2):
            for j in range(1, h - kernel_size // 2):
                minutia_type = self.minutiae_at(binary_image, j, i, kernel_size)
                if minutia_type != "none":
                    # Draw the minutia point as a circle
                    cv.circle(result, (i, j), radius=2, color=colors[minutia_type], thickness=2)

                    # If we have computed an orientation field, get the angle for the block containing this point.
                    if orientation_field is not None:
                        # Determine the block index corresponding to (i, j)
                        block_i = (i - 1) // orientation_block_size
                        block_j = (j - 1) // orientation_block_size
                        # Clamp indices to be within the orientation_field array dimensions
                        block_i = min(block_i, orientation_field.shape[1] - 1)
                        block_j = min(block_j, orientation_field.shape[0] - 1)

                        angle = orientation_field[block_j, block_i]
                        # Set arrow length (adjust as needed)
                        arrow_length = 10
                        # Compute the arrow endpoint based on the angle
                        dx = int(arrow_length * math.cos(angle))
                        dy = int(arrow_length * math.sin(angle))
                        # Draw an arrowed line (using a distinct color, e.g., cyan)
                        cv.arrowedLine(result, (i, j), (i + dx, j + dy), (255, 255, 0), thickness=2, tipLength=0.3)

        return result

    def calculate_angles(self, im, W, smoth=False):
        """
        Estimates the ridge orientation field using anisotropy orientation estimation
        (based on equations in https://pdfs.semanticscholar.org/6e86/1d0b58bdf7e2e2bb0ecbf274cee6974fe13f.pdf).
        The image is partitioned into blocks of width W.
        Returns a 2D array of angles (in radians) for each block.
        """
        # Helper lambdas for gradients
        j1 = lambda x, y: 2 * x * y
        j2 = lambda x, y: x ** 2 - y ** 2

        (h, w) = im.shape
        sobelOperator = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
        ySobel = np.array(sobelOperator, dtype=int)
        xSobel = np.transpose(ySobel)

        # Prepare a list to store block angles
        angles_list = [[] for _ in range(1, h, W)]

        # Compute gradients using Sobel filters
        # The division and multiplication by 125 is used to scale values appropriately.
        Gx_ = cv.filter2D(im / 125, -1, ySobel) * 125
        Gy_ = cv.filter2D(im / 125, -1, xSobel) * 125

        for j in range(1, h, W):
            for i in range(1, w, W):
                nominator = 0
                denominator = 0
                # Sum contributions over the current block
                for l in range(j, min(j + W, h - 1)):
                    for k in range(i, min(i + W, w - 1)):
                        Gx = round(Gx_[l, k])
                        Gy = round(Gy_[l, k])
                        nominator += j1(Gx, Gy)
                        denominator += j2(Gx, Gy)
                if nominator or denominator:
                    angle = (math.pi + math.atan2(nominator, denominator)) / 2
                    angles_list[int((j - 1) // W)].append(angle)
                else:
                    angles_list[int((j - 1) // W)].append(0)

        angles = np.array(angles_list)
        if smoth:
            angles = self.smooth_angles(angles)
        return angles

    def gauss(self, x, y):
        ssigma = 1.0
        return (1 / (2 * math.pi * ssigma)) * math.exp(-(x * x + y * y) / (2 * ssigma))

    def kernel_from_function(self, size, f):
        kernel = []
        for i in range(size):
            row = []
            for j in range(size):
                row.append(f(i - size / 2, j - size / 2))
            kernel.append(row)
        return np.array(kernel)

    def smooth_angles(self, angles):
        """
        Applies a low-pass (Gaussian) filter to the directional board to smooth out
        discontinuities in the orientation field.
        (See https://airccj.org/CSCP/vol7/csit76809.pdf pg91)
        """
        angles = np.array(angles)
        cos_angles = np.cos(angles * 2)
        sin_angles = np.sin(angles * 2)

        kernel = self.kernel_from_function(5, self.gauss)
        cos_angles = cv.filter2D(cos_angles / 125, -1, kernel) * 125
        sin_angles = cv.filter2D(sin_angles / 125, -1, kernel) * 125
        smooth_angles = np.arctan2(sin_angles, cos_angles) / 2

        return smooth_angles

    def get_minutia_points(self, im, kernel_size=3):
        """
        Calculates the minutiae (ridge endings and bifurcations) of the input image,
        and returns a list of points where each point is represented as a tuple:
        (x, y, minutia_type). Note that x corresponds to the column and y to the row.

        :param im: Grayscale fingerprint image.
        :param kernel_size: Size of the neighborhood (e.g., 3 for a 3x3 window).
        :return: List of tuples representing detected minutiae points.
        """
        # Create a binary image where pixels < 10 are set to 1 (ridges)
        binary_image = np.zeros_like(im)
        binary_image[im < 10] = 1
        binary_image = binary_image.astype(np.int8)

        h, w = im.shape
        minutiae_points = []
        # Loop over the image such that the kernel fits in the image.
        # Note: 'i' is used as the x-coordinate (columns) and 'j' as the y-coordinate (rows).
        for i in range(1, w - kernel_size // 2):
            for j in range(1, h - kernel_size // 2):
                m_type = self.minutiae_at(binary_image, j, i, kernel_size)
                if m_type != "none":
                    # Append point as (x, y, type)
                    minutiae_points.append((i, j, m_type))
        return minutiae_points

    def compute_orientation_field(self, image, block_size=32):
        """
        Computes the local ridge orientation for each block of the image using a gradient-based method.
        Returns an orientation field (in radians) of shape (num_blocks_y, num_blocks_x).
        """
        height, width = image.shape
        num_blocks_y = height // block_size
        num_blocks_x = width // block_size
        orientation_field = np.zeros((num_blocks_y, num_blocks_x), dtype=np.float32)

        # Compute gradients over the entire image.
        Ix = cv.Sobel(image, cv.CV_32F, 1, 0, ksize=3)
        Iy = cv.Sobel(image, cv.CV_32F, 0, 1, ksize=3)

        for i in range(num_blocks_y):
            for j in range(num_blocks_x):
                y0 = i * block_size
                x0 = j * block_size
                block_Ix = Ix[y0:y0 + block_size, x0:x0 + block_size]
                block_Iy = Iy[y0:y0 + block_size, x0:x0 + block_size]

                # Use the standard orientation estimation formula:
                # theta = 0.5 * arctan2(2 * sum(Ix*Iy), sum(Ix^2 - Iy^2))
                Vx = 2 * np.sum(block_Ix * block_Iy)
                Vy = np.sum(block_Ix ** 2 - block_Iy ** 2)
                theta = 0.5 * np.arctan2(Vx, Vy)
                # For our purposes, ensure theta is in [0, π)
                if theta < 0:
                    theta += np.pi
                orientation_field[i, j] = theta
        return orientation_field

    def compute_poincare_index(self, orientation_field, i, j):
        """
        Computes the Poincaré index for the block at position (i, j) in the orientation field.
        The index is computed over a 3×3 neighborhood (from (i-1,j-1) to (i+1,j+1)).
        The blocks are assumed to be arranged in a grid.

        Returns:
            The Poincaré index (in radians) for the center block.
        """
        # Extract the 3x3 neighborhood.
        neighborhood = orientation_field[i - 1:i + 2, j - 1:j + 2]
        # We want to traverse the 8 neighbors in a circular (clockwise) order:
        # Order: top-left, top, top-right, right, bottom-right, bottom, bottom-left, left.
        angles = [
            neighborhood[0, 0],
            neighborhood[0, 1],
            neighborhood[0, 2],
            neighborhood[1, 2],
            neighborhood[2, 2],
            neighborhood[2, 1],
            neighborhood[2, 0],
            neighborhood[1, 0]
        ]
        total = 0.0
        for k in range(8):
            a = angles[k]
            b = angles[(k + 1) % 8]
            diff = b - a
            # Adjust for the circular nature of angles.
            if diff > np.pi / 2:
                diff -= np.pi
            elif diff < -np.pi / 2:
                diff += np.pi
            total += diff
        return total

    def find_core_point(self, image, block_size=32, poincare_threshold=1):
        """
        Finds the core point in the fingerprint image by:
          1. Computing the block-based orientation field.
          2. Computing the Poincaré index for each non-border block.
          3. Selecting the block with the highest positive Poincaré index (if above a threshold).

        The core point is assumed to correspond to the northmost loop-type singular point.

        :param image: Grayscale fingerprint image.
        :param block_size: Size of the blocks for orientation estimation.
        :param poincare_threshold: Minimum absolute Poincaré index to consider a block as a candidate.
        :return: (core_x, core_y) in image coordinates, or None if no candidate is found.
        """
        orientation_field = self.compute_orientation_field(image, block_size)
        num_blocks_y, num_blocks_x = orientation_field.shape
        candidates = []

        # Skip the boundary blocks.
        for i in range(1, num_blocks_y - 1):
            for j in range(1, num_blocks_x - 1):
                index = self.compute_poincare_index(orientation_field, i, j)
                if abs(index) > poincare_threshold:
                    # Store candidate as (block_row, block_col, index)
                    candidates.append((i, j, index))

        if not candidates:
            return None

        # For a loop fingerprint, the core point is typically a positive singular point.
        # Choose the candidate with the highest index value.
        best_candidate = max(candidates, key=lambda x: x[2])
        best_i, best_j, best_index = best_candidate

        # Optionally, if multiple candidates exist, one could choose the one with the lowest block row index
        # (i.e., the northmost). For simplicity, here we choose the maximum index.

        # Convert block coordinates to image coordinates (center of the block).
        core_x = int((best_j + 0.5) * block_size)
        core_y = int((best_i + 0.5) * block_size)
        return core_x, core_y

    def calculate_angles(self, im, W, smoth=False):
        """
        Estimates the dominant orientation for each W×W block using anisotropy estimation.
        Returns a 2D array of angles (in radians) for each block.
        """
        # helper lambdas
        j1 = lambda x, y: 2 * x * y
        j2 = lambda x, y: x ** 2 - y ** 2

        (h, w) = im.shape
        sobelOperator = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
        ySobel = np.array(sobelOperator, dtype=int)
        xSobel = np.transpose(ySobel)

        # Prepare a list to store block angles
        angles_list = [[] for _ in range(1, h, W)]

        # Compute gradients using Sobel filters.
        # The division and multiplication by 125 is used for scaling.
        Gx_ = cv.filter2D(im / 125, -1, ySobel) * 125
        Gy_ = cv.filter2D(im / 125, -1, xSobel) * 125

        for j in range(1, h, W):
            for i in range(1, w, W):
                nominator = 0
                denominator = 0
                for l in range(j, min(j + W, h - 1)):
                    for k in range(i, min(i + W, w - 1)):
                        Gx = round(Gx_[l, k])
                        Gy = round(Gy_[l, k])
                        nominator += j1(Gx, Gy)
                        denominator += j2(Gx, Gy)
                if nominator or denominator:
                    # This formula gives the dominant orientation for the block.
                    angle = (math.pi + math.atan2(nominator, denominator)) / 2
                    angles_list[int((j - 1) // W)].append(angle)
                else:
                    angles_list[int((j - 1) // W)].append(0)

        angles = np.array(angles_list)
        if smoth:
            angles = angles
        return angles

    def compute_block_variance(self, block):
        """
        Computes a circular variance measure for the orientations in a block.
        Uses pixelwise gradients from Sobel operators.
        Returns a variance value between 0 and 1, where 0 indicates a very consistent orientation.
        """
        # Compute gradients for the block
        grad_x = cv.Sobel(block, cv.CV_64F, 1, 0, ksize=3)
        grad_y = cv.Sobel(block, cv.CV_64F, 0, 1, ksize=3)
        # Calculate orientation (angle) for each pixel
        angles = np.arctan2(grad_y, grad_x)
        # To handle the circular nature of angles, double them
        sin2 = np.sin(2 * angles)
        cos2 = np.cos(2 * angles)
        mean_sin2 = np.mean(sin2)
        mean_cos2 = np.mean(cos2)
        R = np.sqrt(mean_sin2 ** 2 + mean_cos2 ** 2)
        variance = 1 - R  # variance is 0 for consistent angles, 1 for highly spread out
        return variance

    def get_core_point(self, image, W):
        ret_list = []
        core_point = self.find_core_point(image, block_size=64, poincare_threshold=2)

        if core_point is not None:
            core_x, core_y = core_point
            image_color = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
            cv.circle(image_color, (core_x, core_y), 5, (0, 0, 255), 2)

            orientation_field = self.calculate_angles(image, 480, smoth=False)
            output = np.ones_like(image) * 255
            rows, cols = orientation_field.shape
            for i in range(rows):
                for j in range(cols):
                    angle = orientation_field[i, j]

                    # Determine the block coordinates in the original image
                    y_start = i * W
                    x_start = j * W
                    y_end = min(y_start + W, image.shape[0])
                    x_end = min(x_start + W, image.shape[1])
                    block = image[y_start:y_end, x_start:x_end]

                    # Compute the circular variance (0 means strong orientation, 1 means very variable)
                    var = self.compute_block_variance(block)

                    # For visualization, we set line length proportional to (1 - variance)
                    line_length = int((1 - var) * (W / 2))
                    # Optionally, you could choose a fixed length if you only want to show orientation.

                    # Find the center of the current block
                    center_x = x_start + (x_end - x_start) // 2
                    center_y = y_start + (y_end - y_start) // 2

                    # Calculate line endpoints using the computed angle
                    x_offset = int(line_length * np.cos(angle))
                    y_offset = int(line_length * np.sin(angle))
                    pt1 = (center_x - x_offset, center_y - y_offset)
                    pt2 = (center_x + x_offset, center_y + y_offset)

                    # Draw the line on the output image (black color, thickness 1)
                    cv.line(output, pt1, pt2, (0, 0, 0), 1)
                    ret_list.append((pt2, pt1))
                    ret_list.append((core_x, core_y))

        return ret_list

    def SAVE_DATA(self, thined_image_file, output_file="output.json"):
        im = thined_image_file

        ending_points, bifurcation_points = [], []

        result = self.get_core_point(im, 480)
        # print(result)
        # Adjust kernel_size as needed
        kernel_size = 3

        points = self.get_minutia_points(im, kernel_size)
        for pt in points:
            if pt[2] == "ending":
                ending_points.append((pt[0], pt[1]))
            if pt[2] == "bifurcation":
                bifurcation_points.append((pt[0], pt[1]))

        if len(result) == 0:
            result = [[(0, 0), (0, 0)], (0, 0)]
        # print(result)

        side_threshold = 30
        distance_threshold = 15
        ending_points_filtered = []
        for pt in ending_points:
            flag = True
            if side_threshold > pt[0] or pt[0] > im.shape[0] - side_threshold:
                continue
            if side_threshold > pt[1] or pt[1] > im.shape[1] - side_threshold:
                continue

            for pt2 in ending_points:
                if math.sqrt(abs(pt[0] - pt2[0]) ** 2 + abs(pt[1] - pt2[1]) ** 2) < distance_threshold and pt2 != pt:
                    flag = False
                    break
            if flag:
                ending_points_filtered.append(pt)

        bifurcation_points_filtered = []
        for pt in bifurcation_points:
            flag = True
            if side_threshold > pt[0] or pt[0] > im.shape[0] - side_threshold:
                continue
            if side_threshold > pt[1] or pt[1] > im.shape[1] - side_threshold:
                continue
            for pt2 in bifurcation_points:
                if math.sqrt(abs(pt[0] - pt2[0]) ** 2 + abs(pt[1] - pt2[1]) ** 2) < distance_threshold and pt2 != pt:
                    # and side_threshold < pt[0] < im.shape[0] - side_threshold\
                    # and side_threshold < pt[1] < im.shape[1] - side_threshold:
                    flag = False
                    break
            if flag:
                bifurcation_points_filtered.append(pt)

        im_color = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)

        for (x, y) in ending_points_filtered:
            cv2.circle(im_color, (x, y), radius=3, color=(255, 64, 64), thickness=2)

        for (x, y) in bifurcation_points_filtered:
            cv2.circle(im_color, (x, y), radius=3, color=(0, 64, 0), thickness=2)

        cv2.circle(im_color, result[0][0], radius=3, color=(0, 0, 255), thickness=2)
        cv2.circle(im_color, result[0][1], radius=3, color=(0, 0, 255), thickness=2)
        cv2.circle(im_color, result[1], radius=3, color=(0, 255, 255), thickness=2)

        final_list = []
        final_list.extend(ending_points_filtered)
        final_list.extend(bifurcation_points_filtered)
        core_point = result[1]
        distance_vector = [self.distance(core_point, a) for a in final_list]

        # ending_points_filtered_vector = [self.distance(core_point, a) for a in ending_points_filtered]
        # bifurcation_points_filtered_vector = [self.distance(core_point, a) for a in bifurcation_points_filtered]
        #
        # distance_vector = ([ending_points_filtered_vector, bifurcation_points_filtered_vector])
        # distance_vector = [].extend(ending_points_filtered_vector)
        # distance_vector = [].extend(bifurcation_points_filtered_vector)

        self.save_data(distance_vector=distance_vector, core_point=core_point, munitia_points=final_list,
                       output_file=output_file)

    def CHECK_FINGERPRINT(self, thined_image_file, database_file="output.json"):
        im = cv.imread(thined_image_file, cv.IMREAD_GRAYSCALE)

        ending_points, bifurcation_points = [], []

        result = self.get_core_point(im, 480)
        kernel_size = 3

        points = self.get_minutia_points(im, kernel_size)
        for pt in points:
            if pt[2] == "ending":
                ending_points.append((pt[0], pt[1]))
            if pt[2] == "bifurcation":
                bifurcation_points.append((pt[0], pt[1]))

        side_threshold = 30
        distance_threshold = 15
        ending_points_filtered = []
        for pt in ending_points:
            flag = True
            if side_threshold > pt[0] or pt[0] > im.shape[0] - side_threshold:
                continue
            if side_threshold > pt[1] or pt[1] > im.shape[1] - side_threshold:
                continue

            for pt2 in ending_points:
                if math.sqrt(abs(pt[0] - pt2[0]) ** 2 + abs(pt[1] - pt2[1]) ** 2) < distance_threshold and pt2 != pt:
                    flag = False
                    break
            if flag:
                ending_points_filtered.append(pt)

        bifurcation_points_filtered = []
        for pt in bifurcation_points:
            flag = True
            if side_threshold > pt[0] or pt[0] > im.shape[0] - side_threshold:
                continue
            if side_threshold > pt[1] or pt[1] > im.shape[1] - side_threshold:
                continue
            for pt2 in bifurcation_points:
                if math.sqrt(abs(pt[0] - pt2[0]) ** 2 + abs(pt[1] - pt2[1]) ** 2) < distance_threshold and pt2 != pt:
                    # and side_threshold < pt[0] < im.shape[0] - side_threshold\
                    # and side_threshold < pt[1] < im.shape[1] - side_threshold:
                    flag = False
                    break
            if flag:
                bifurcation_points_filtered.append(pt)

        im_color = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)

        for (x, y) in ending_points_filtered:
            cv2.circle(im_color, (x, y), radius=3, color=(255, 64, 64), thickness=2)

        for (x, y) in bifurcation_points_filtered:
            cv2.circle(im_color, (x, y), radius=3, color=(0, 64, 0), thickness=2)

        cv2.circle(im_color, result[0][0], radius=3, color=(0, 0, 255), thickness=2)
        cv2.circle(im_color, result[0][1], radius=3, color=(0, 0, 255), thickness=2)
        cv2.circle(im_color, result[1], radius=3, color=(0, 255, 255), thickness=2)

        final_list = []
        final_list.extend(ending_points_filtered)
        final_list.extend(bifurcation_points_filtered)
        core_point = result[1]

        distance_vector = [self.distance(core_point, a) for a in final_list]

        # ending_points_filtered_vector = [self.distance(core_point, a) for a in ending_points_filtered]
        # bifurcation_points_filtered_vector = [self.distance(core_point, a) for a in bifurcation_points_filtered]
        #
        # distance_vector = ([ending_points_filtered_vector, bifurcation_points_filtered_vector])
        # distance_vector = [].extend(ending_points_filtered_vector)
        # distance_vector = [].extend(bifurcation_points_filtered_vector)

        loaded_data = self.load_data(database_file)
        # print(distance_vector)
        # print(loaded_data["distance_vector_core_as_origin"])
        if (loaded_data["distance_vector_core_as_origin"]) == distance_vector:
            print("SUCCESSFULL AUTHENTICATION")
            return True
        else:
            print("AUTHENTICATION FAILED")
            return False

    def match_geneticalgorithm(self):

        def apply_transformation(points, theta, scale, dx, dy):
            """
            Apply an affine transformation to a set of 2D points.

            Parameters:
                points: numpy array of shape (N, 2) representing (x, y) coordinates.
                theta: rotation angle in radians.
                scale: uniform scaling factor.
                dx, dy: translation values.

            Returns:
                Transformed points as a numpy array of shape (N, 2).
            """
            # Rotation matrix
            R = np.array([[np.cos(theta), -np.sin(theta)],
                          [np.sin(theta), np.cos(theta)]])

            # Scaling matrix (uniform scaling)
            S = np.array([[scale, 0],
                          [0, scale]])

            # Combined transformation (rotation + scaling)
            transformed_points = np.dot(points, (S @ R).T)

            # Apply translation
            transformed_points += np.array([dx, dy])

            return transformed_points

        # -------------------------------
        # Fitness Function
        # -------------------------------

        def compute_fitness(candidate, contactless_minutiae, contact_based_minutiae, threshold=5.0):
            """
            Compute fitness as the number of matching minutiae.

            Parameters:
                candidate: tuple (theta, scale, dx, dy) representing transformation parameters.
                contactless_minutiae: numpy array of shape (N, 2) for the contactless fingerprint.
                contact_based_minutiae: numpy array of shape (M, 2) for the contact-based fingerprint.
                threshold: maximum allowed distance for two minutiae to be considered a match.

            Returns:
                fitness score (higher is better).
            """
            theta, scale, dx, dy = candidate
            transformed_points = apply_transformation(contactless_minutiae, theta, scale, dx, dy)
            matches = 0

            # For each transformed minutia, check if a match exists in the contact-based set.
            for pt in transformed_points:
                distances = np.linalg.norm(contact_based_minutiae - pt, axis=1)
                if np.min(distances) < threshold:
                    matches += 1

            return matches

        # -------------------------------
        # Genetic Algorithm Operators
        # -------------------------------

        def tournament_selection(population, fitnesses, tournament_size=3):
            """
            Select a candidate solution using tournament selection.

            Parameters:
                population: list of candidate solutions.
                fitnesses: list of fitness scores corresponding to the population.
                tournament_size: number of candidates to sample for the tournament.

            Returns:
                A candidate solution (tuple of parameters).
            """
            selected_indices = random.sample(range(len(population)), tournament_size)
            best_candidate = max(selected_indices, key=lambda i: fitnesses[i])
            return population[best_candidate]

        def crossover(parent1, parent2):
            """
            Perform a simple arithmetic crossover between two candidate solutions.

            Parameters:
                parent1, parent2: tuples representing candidate solutions (theta, scale, dx, dy).

            Returns:
                A new candidate solution obtained by averaging the parameters.
            """
            theta = (parent1[0] + parent2[0]) / 2.0
            scale = (parent1[1] + parent2[1]) / 2.0
            dx = (parent1[2] + parent2[2]) / 2.0
            dy = (parent1[3] + parent2[3]) / 2.0
            return (theta, scale, dx, dy)

        def mutate(candidate, mutation_rate=0.1):
            """
            Mutate a candidate solution by adding small random changes.

            Parameters:
                candidate: tuple (theta, scale, dx, dy).
                mutation_rate: probability of mutating each parameter.

            Returns:
                A mutated candidate solution.
            """
            theta, scale, dx, dy = candidate
            if random.random() < mutation_rate:
                theta += np.random.normal(0, 0.1)
            if random.random() < mutation_rate:
                scale += np.random.normal(0, 0.05)
            if random.random() < mutation_rate:
                dx += np.random.normal(0, 1)
            if random.random() < mutation_rate:
                dy += np.random.normal(0, 1)
            return (theta, scale, dx, dy)

        # -------------------------------
        # Genetic Algorithm Main Loop
        # -------------------------------

        def genetic_algorithm(contactless_minutiae, contact_based_minutiae,
                              population_size=50, generations=100, mutation_rate=0.1, threshold=5.0):
            """
            Run the genetic algorithm to optimize transformation parameters for fingerprint matching.

            Parameters:
                contactless_minutiae: numpy array of shape (N, 2) from the contactless fingerprint.
                contact_based_minutiae: numpy array of shape (M, 2) from the contact-based fingerprint.
                population_size: number of candidate solutions in each generation.
                generations: number of generations to evolve.
                mutation_rate: probability of mutation for each parameter.
                threshold: distance threshold for matching minutiae.

            Returns:
                The best candidate transformation parameters (theta, scale, dx, dy).
            """
            # Initialize a random population of candidate solutions.
            population = []
            for _ in range(population_size):
                theta = np.random.uniform(-np.pi, np.pi)
                scale = np.random.uniform(0.8, 1.2)
                dx = np.random.uniform(-10, 10)
                dy = np.random.uniform(-10, 10)
                population.append((theta, scale, dx, dy))

            best_candidate = None
            best_fitness = -np.inf

            # Evolve the population for a set number of generations.
            for generation in range(generations):
                fitnesses = [
                    compute_fitness(candidate, contactless_minutiae, contact_based_minutiae, threshold)
                    for candidate in population
                ]
                current_best = max(fitnesses)
                if current_best > best_fitness:
                    best_fitness = current_best
                    best_candidate = population[np.argmax(fitnesses)]
                print(f"Generation {generation}: Best Fitness = {current_best}")

                # Create a new population with elitism (carry over the best candidate)
                new_population = [population[np.argmax(fitnesses)]]
                while len(new_population) < population_size:
                    parent1 = tournament_selection(population, fitnesses)
                    parent2 = tournament_selection(population, fitnesses)
                    child = crossover(parent1, parent2)
                    child = mutate(child, mutation_rate)
                    new_population.append(child)
                population = new_population

            return best_candidate

        contactless_csv = "./contactless_minutiae_points/70_minutiae.csv"
        contact_based_csv = "./contact_minutiae_points/131_minutiae.csv"

        # Read the CSV files. We assume that the CSV files have at least 4 columns,
        # and we use only the first two columns (x, y coordinates) for alignment.
        contactless_df = pd.read_csv(contactless_csv)
        contact_based_df = pd.read_csv(contact_based_csv)

        contactless_minutiae = contactless_df.iloc[:, :2].to_numpy()  # Use first two columns (x, y)
        contact_based_minutiae = contact_based_df.iloc[:, :2].to_numpy()  # Use first two columns (x, y)

        # Run the genetic algorithm to find the best transformation parameters.
        best_parameters = genetic_algorithm(
            contactless_minutiae, contact_based_minutiae,
            population_size=50,  # Adjust as needed
            generations=100,  # Adjust as needed
            mutation_rate=0.1,  # Adjust as needed
            threshold=5.0  # Matching threshold (in pixels)
        )
        print("\nOptimized Transformation Parameters (theta, scale, dx, dy):", best_parameters)

        # Compute and print the final similarity score
        final_fitness = compute_fitness(best_parameters, contactless_minutiae, contact_based_minutiae, threshold=5.0)
        print("Final Similarity Score (number of matching minutiae):", final_fitness)

    def match_houghtransformation(self):
        pass

    def calculate_angles(self, im, W, smoth=False):
        """
        anisotropy orientation estimate, based on equations 5 from:
        https://pdfs.semanticscholar.org/6e86/1d0b58bdf7e2e2bb0ecbf274cee6974fe13f.pdf
        :param im:
        :param W: int width of the ridge
        :return: array
        """
        j1 = lambda x, y: 2 * x * y
        j2 = lambda x, y: x ** 2 - y ** 2
        j3 = lambda x, y: x ** 2 + y ** 2

        (y, x) = im.shape

        sobelOperator = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
        ySobel = np.array(sobelOperator).astype(int)
        xSobel = np.transpose(ySobel).astype(int)

        result = [[] for i in range(1, y, W)]

        Gx_ = cv2.filter2D(im / 125, -1, ySobel) * 125
        Gy_ = cv2.filter2D(im / 125, -1, xSobel) * 125

        for j in range(1, y, W):
            for i in range(1, x, W):
                nominator = 0
                denominator = 0
                for l in range(j, min(j + W, y - 1)):
                    for k in range(i, min(i + W, x - 1)):
                        Gx = round(Gx_[l, k])  # horizontal gradients at l, k
                        Gy = round(Gy_[l, k])  # vertial gradients at l, k
                        nominator += j1(Gx, Gy)
                        denominator += j2(Gx, Gy)

                if nominator or denominator:
                    angle = (math.pi + math.atan2(nominator, denominator)) / 2
                    result[int((j - 1) // W)].append(angle)
                else:
                    result[int((j - 1) // W)].append(0)

        result = np.array(result)

        if smoth:
            result = self.smooth_angles(result)

        return result

    def gauss(self, x, y):
        ssigma = 1.0
        return (1 / (2 * math.pi * ssigma)) * math.exp(-(x * x + y * y) / (2 * ssigma))

    def kernel_from_function(self, size, f):
        kernel = [[] for i in range(0, size)]
        for i in range(0, size):
            for j in range(0, size):
                kernel[i].append(f(i - size / 2, j - size / 2))
        return kernel

    def smooth_angles(self, angles):
        """
        reference: https://airccj.org/CSCP/vol7/csit76809.pdf pg91
        Practically, it is possible to have a block so noisy that the directional estimate is completely false.
        This then causes a very large angular variation between two adjacent blocks. However, a
        fingerprint has some directional continuity, such a variation between two adjacent blocks is then
        representative of a bad estimate. To eliminate such discontinuities, a low-pass filter is applied to
        the directional board.
        :param angles:
        :return:
        """
        angles = np.array(angles)
        cos_angles = np.cos(angles.copy() * 2)
        sin_angles = np.sin(angles.copy() * 2)

        kernel = np.array(self.kernel_from_function(5, self.gauss))

        cos_angles = cv2.filter2D(cos_angles / 125, -1, kernel) * 125
        sin_angles = cv2.filter2D(sin_angles / 125, -1, kernel) * 125
        smooth_angles = np.arctan2(sin_angles, cos_angles) / 2

        return smooth_angles

    def get_line_ends(self, i, j, W, tang):
        if -1 <= tang <= 1:
            begin = (i, int((-W / 2) * tang + j + W / 2))
            end = (i + W, int((W / 2) * tang + j + W / 2))
        else:
            begin = (int(i + W / 2 + W / (2 * tang)), j + W // 2)
            end = (int(i + W / 2 - W / (2 * tang)), j - W // 2)
        return (begin, end)

    def visualize_angles(self, im, mask, angles, W):
        (y, x) = im.shape
        result = cv2.cvtColor(np.zeros(im.shape, np.uint8), cv2.COLOR_GRAY2RGB)
        mask_threshold = (W - 1) ** 2
        for i in range(1, x, W):
            for j in range(1, y, W):
                radian = np.sum(mask[j - 1:j + W, i - 1:i + W])
                if radian > mask_threshold:
                    tang = math.tan(angles[(j - 1) // W][(i - 1) // W])
                    (begin, end) = self.get_line_ends(i, j, W, tang)
                    cv2.line(result, begin, end, color=(255, 255, 0))

        cv2.resize(result, im.shape, result)
        return result

    class DatasetPreprocessing:
        def __init__(self, dataset_path):
            self.dataset_path = dataset_path
            self.local_dataset_basedir = FingerpintRecognition().local_basedir

            for directory in FingerpintRecognition().directories:
                os.makedirs(directory, exist_ok=True)

        @execution_timer
        def copy_database_to_local_dir(self, src_folder, dest_folder, force=True):
            counter = 0
            print(src_folder)
            print(dest_folder)
            for file in os.listdir(src_folder):
                if file.endswith(".tif") or file.endswith(".png") or file.endswith(".jpg") or file.endswith(".jpeg"):
                    input_path = os.path.join(src_folder, file)
                    output_path = os.path.join(dest_folder, f"{counter}.png")
                    if not os.path.isfile(output_path) or force:
                        shutil.copy(input_path, output_path)
                        counter += 1

        @execution_timer
        def convert_dataset_to_grayscale(self, src_folder, dest_folder, force=True):
            for file in os.listdir(src_folder):
                src_path = os.path.join(src_folder, file)
                dest_path = os.path.join(dest_folder, file)  # Save as numbered .png
                if not os.path.isfile(dest_path) or force:
                    with Image.open(src_path) as img:
                        img = img.convert("L")
                        img.save(dest_path, format="PNG")

        # @execution_timer
        # def filter_grayscale_by_segmentation(self, src_folder, dest_folder):
        #     # Parameters
        #     for file in os.listdir(src_folder):
        #         src_path = os.path.join(src_folder, file)
        #         dest_path = os.path.join(dest_folder, file)
        #
        #         if not os.path.isfile(dest_path):
        #             pass

        @execution_timer
        def enhancement_directory(self, src_folder, dest_folder, force=True):
            for file in os.listdir(src_folder):

                src_path = os.path.join(src_folder, file)
                dest_path = os.path.join(dest_folder, file)

                if not os.path.isfile(dest_path) or force:
                    image = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
                    if image is not None:
                        normalized_image = self.enhancement(image)
                        cv2.imwrite(dest_path, normalized_image)
                    else:
                        print(f"Warning: Could not read {src_path} as an image.")

        def enhancement(self, image, desired_m=100.0, desired_v=100.0):

            # Compute current mean and variance
            current_mean = np.mean(image)
            current_variance = np.var(image)
            # print(current_variance, current_mean)
            desired_v = current_variance + current_variance * 0.20
            desired_m = current_mean - current_mean * 0.20
            # Avoid division by zero if variance is very small
            if current_variance < 1e-6:
                return image.copy()

            # Normalize image using vectorized operations
            normalized_image = (image - current_mean) / np.sqrt(current_variance)  # Zero-mean, unit-variance
            normalized_image = normalized_image * np.sqrt(
                desired_v) + desired_m  # Scale to desired mean and variance

            # Clip to valid pixel range and convert to uint8
            normalized_image = np.clip(normalized_image, 0, 255).astype(np.uint8)
            return normalized_image

        @execution_timer
        def segmentation_directory(self, src_folder, dest_folder, saving_all=False):
            for file in os.listdir(src_folder):

                src_path = os.path.join(src_folder, file)
                dest_path_binary = os.path.join(dest_folder, file.replace(".", "-binarymask."))
                dest_path_resized = os.path.join(dest_folder, file.replace(".", "-resizedmask."))
                dest_path_seg = os.path.join(dest_folder, file.replace(".", "-seg."))

                image = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
                if image is not None:

                    resized_image, binary_mask, segmented_mask = self.generate_unet_model_output(src_path)

                    cv2.imwrite(dest_path_resized, resized_image)
                    if saving_all:
                        cv2.imwrite(dest_path_binary, binary_mask)
                        cv2.imwrite(dest_path_seg, segmented_mask)
                else:
                    print(f"Warning: Could not read {src_path} as an image.")

        def segmentation(self, image, block_size=8, threshold=0.2):
            """
            Returns mask identifying the ROI. Calculates the standard deviation in each image block and threshold the ROI
            It also normalises the intesity values of
            the image so that the ridge regions have zero mean, unit standard
            deviation.
            :param image: Image
            :param block_size: size of the block
            :param threshold: std threshold
            :return: segmented_image
            """

            (y, x) = image.shape
            threshold = np.std(image) * threshold
            overall_mean = np.mean(image)

            # Get image dimensions (rows, columns)
            height, width = image.shape

            # Initialize the segmented image as zeros (black image)
            segmented_image = image.copy()

            # Process each block of the image
            for j in range(0, height, block_size):
                for i in range(0, width, block_size):
                    # Determine the block boundaries
                    i_end = min(i + block_size, width)
                    j_end = min(j + block_size, height)

                    # Extract the block from the image
                    block = image[j:j_end, i:i_end]
                    block_mean = np.mean(block)

                    # If the block mean is greater than the overall mean, mark the block in the segmented image
                    if block_mean > overall_mean + 20:
                        segmented_image[j:j_end, i:i_end] = 255

            return segmented_image

            # return segmented_image, norm_img, mask

        def train_unet_model(self, num_epochs=50, inputbasepath="PrivateDatabase/ValidDataset/finger-"):
            # 1. Create a custom Dataset

            class FingerDataset(Dataset):
                def __init__(self, file_list, transform=None):
                    """
                    file_list: list of tuples (image_path, mask_path)
                    transform: optional transformations that operate on both image and mask.
                    """
                    self.file_list = file_list
                    self.transform = transform

                def __len__(self):
                    return len(self.file_list)

                def __getitem__(self, idx):
                    image_path, mask_path = self.file_list[idx]

                    # Load image using Pillow. Pillow loads RGB images by default.
                    image = Image.open(image_path).convert("RGB")
                    # For mask, load as grayscale.
                    mask = Image.open(mask_path).convert("L")

                    # Resize both image and mask to 1024x1024.
                    # For the image, use bilinear interpolation.
                    image = image.resize((1024, 1024), Image.BILINEAR)
                    # For the mask, use nearest neighbor to avoid interpolation artifacts.
                    mask = mask.resize((1024, 1024), Image.NEAREST)

                    # Convert images to numpy arrays.
                    image = np.array(image).astype(np.float32) / 255.0
                    mask = np.array(mask).astype(np.float32) / 255.0

                    # For the mask, add a channel dimension if needed.
                    if mask.ndim == 2:
                        mask = np.expand_dims(mask, axis=0)

                    # For the image, transpose to (C, H, W)
                    image = np.transpose(image, (2, 0, 1))

                    # Apply additional transforms if provided.
                    if self.transform:
                        augmented = self.transform(image=image, mask=mask)
                        image = augmented['image']
                        mask = augmented['mask']

                    return torch.tensor(image), torch.tensor(mask)

            class DoubleConv(nn.Module):
                """Two consecutive convolutional layers with BatchNorm and ReLU."""

                def __init__(self, in_channels, out_channels):
                    super(DoubleConv, self).__init__()
                    self.double_conv = nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True)
                    )

                def forward(self, x):
                    return self.double_conv(x)

            class UNet(nn.Module):
                def __init__(self, n_channels, n_classes):
                    super(UNet, self).__init__()
                    self.inc = DoubleConv(n_channels, 64)
                    self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
                    self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
                    self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
                    self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(512, 1024))
                    self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
                    self.conv1 = DoubleConv(1024, 512)
                    self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
                    self.conv2 = DoubleConv(512, 256)
                    self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
                    self.conv3 = DoubleConv(256, 128)
                    self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
                    self.conv4 = DoubleConv(128, 64)
                    self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

                def forward(self, x):
                    # Encoder path
                    x1 = self.inc(x)
                    x2 = self.down1(x1)
                    x3 = self.down2(x2)
                    x4 = self.down3(x3)
                    x5 = self.down4(x4)
                    # Decoder path with skip connections
                    x = self.up1(x5)
                    x = torch.cat([x, x4], dim=1)
                    x = self.conv1(x)
                    x = self.up2(x)
                    x = torch.cat([x, x3], dim=1)
                    x = self.conv2(x)
                    x = self.up3(x)
                    x = torch.cat([x, x2], dim=1)
                    x = self.conv3(x)
                    x = self.up4(x)
                    x = torch.cat([x, x1], dim=1)
                    x = self.conv4(x)
                    logits = self.outc(x)
                    return logits

            # # Example usage:
            # input_masks = 142
            # inputbasepath = "PrivateDatabase/ValidDataset/finger-"
            #
            # # Create the dataset list as specified
            # dataset_list = []
            # for i in range(1, 1 + input_masks):
            #     dataset_list.append(
            #         [cv2.imread(inputbasepath + str(i) + ".jpeg"),
            #          cv2.imread(inputbasepath + str(i) + "-mask.png", cv2.IMREAD_GRAYSCALE)])

            input_masks = 142
            inputbasepath = "PrivateDatabase/ValidDataset/finger-"
            file_list = []
            for i in range(1, input_masks + 1):
                image_path = str(inputbasepath + f"{i}.jpeg")
                mask_path = str(inputbasepath + f"{i}-mask.png")
                file_list.append((image_path, mask_path))

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = UNet(n_channels=3, n_classes=1).to(device)

            dataset = FingerDataset(file_list)
            dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

            input("Enter to proceed -1 ")
            criterion = nn.BCEWithLogitsLoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

            # 5. Training loop
            input("Ready for training? Enter to proceed")

            num_epochs = 50
            for epoch in range(num_epochs):
                print("Epoch Started :", epoch)
                model.train()
                epoch_loss = 0.0
                epoch_start_time = time.time()
                c = 0
                for images, masks in dataloader:
                    images = images.to(device)  # shape: (B, 3, H, W)
                    masks = masks.to(device)  # shape: (B, 1, H, W)

                    optimizer.zero_grad()
                    outputs = model(images)  # outputs shape: (B, 1, H, W)
                    loss = criterion(outputs, masks)
                    loss.backward()
                    optimizer.step()
                    print(f"{c}/142 done. Time >", time.time() - epoch_start_time)
                    c += 1
                    epoch_loss += loss.item()

                avg_loss = epoch_loss / len(dataloader)
                print("Epoch Loss", epoch_loss)
                print("Time taken", time.time() - epoch_start_time)
                print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {avg_loss:.4f}")

                if epoch != 0 and epoch % 2 == 0:
                    torch.save(model.state_dict(), f'unet_model{epoch}.pth')
                    print("Model saved as", f'unet_model{epoch}.pth')

            # After finishing training, save the model's state_dict
            torch.save(model.state_dict(), 'unet_model.pth')
            print("Model saved as unet_model_new.pth")

        def generate_unet_model_output(self, image_path):

            def get_finger_from_image(image_path, model=None, device=None):
                if model is None or device is None:
                    # Define the DoubleConv module used in UNet
                    class DoubleConv(nn.Module):
                        def __init__(self, in_channels, out_channels):  # Use __init__ instead of _init_
                            super(DoubleConv, self).__init__()
                            self.double_conv = nn.Sequential(
                                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                                nn.BatchNorm2d(out_channels),
                                nn.ReLU(inplace=True),
                                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                                nn.BatchNorm2d(out_channels),
                                nn.ReLU(inplace=True)
                            )

                        def forward(self, x):
                            return self.double_conv(x)

                    # Define the UNet architecture
                    class UNet(nn.Module):
                        def __init__(self, n_channels, n_classes):  # Use __init__ instead of _init_
                            super(UNet, self).__init__()
                            self.inc = DoubleConv(n_channels, 64)
                            self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
                            self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
                            self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
                            self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(512, 1024))
                            self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
                            self.conv1 = DoubleConv(1024, 512)
                            self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
                            self.conv2 = DoubleConv(512, 256)
                            self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
                            self.conv3 = DoubleConv(256, 128)
                            self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
                            self.conv4 = DoubleConv(128, 64)
                            self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

                        def forward(self, x):
                            # Encoder
                            x1 = self.inc(x)
                            x2 = self.down1(x1)
                            x3 = self.down2(x2)
                            x4 = self.down3(x3)
                            x5 = self.down4(x4)
                            # Decoder with skip connections
                            x = self.up1(x5)
                            x = torch.cat([x, x4], dim=1)
                            x = self.conv1(x)
                            x = self.up2(x)
                            x = torch.cat([x, x3], dim=1)
                            x = self.conv2(x)
                            x = self.up3(x)
                            x = torch.cat([x, x2], dim=1)
                            x = self.conv3(x)
                            x = self.up4(x)
                            x = torch.cat([x, x1], dim=1)
                            x = self.conv4(x)
                            logits = self.outc(x)
                            return logits

                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

                    model_path = 'unet_model14.pth'

                    # Initialize the model and load saved weights.
                    model = UNet(n_channels=3, n_classes=1).to(device)
                    model.load_state_dict(torch.load(model_path, map_location=device))
                    print(f"Model loaded from {model_path}")

                def test_finger_image(model, image_path, device):
                    """
                    Preprocess the finger image, pass it through the model, and return the predicted binary mask.
                    """
                    # Load the finger image
                    finger_image = cv2.imread(image_path)
                    if finger_image is None:
                        raise FileNotFoundError(f"Could not load image from {image_path}")

                    # Preprocessing:
                    img_resized = cv2.resize(finger_image, (480, 480), interpolation=cv2.INTER_LINEAR)
                    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                    img_normalized = img_rgb.astype(np.float32) / 255.0
                    img_transposed = np.transpose(img_normalized, (2, 0, 1))
                    img_tensor = torch.tensor(img_transposed).unsqueeze(0).to(device)

                    # Inference:
                    model.eval()
                    with torch.no_grad():
                        output = model(img_tensor)  # Expected output shape: (1, 1, 1024, 1024)
                        output = torch.sigmoid(output)
                        # Threshold at 0.5 to obtain a binary mask.
                        pred_mask = (output > 0.5).float()

                    # Remove batch and channel dimensions and convert to uint8.
                    pred_mask_np = pred_mask.squeeze().cpu().numpy()
                    pred_mask_np = (pred_mask_np * 255).astype(np.uint8)
                    return pred_mask_np

                # Test the finger image.
                predicted_mask = test_finger_image(model, image_path, device)

                # Read the original image to later apply cropping based on original dimensions.
                image = cv2.imread(image_path)
                target_height, target_width = image.shape[:2]

                # Resize the predicted mask to match the original image dimensions.
                predicted_mask = cv2.resize(predicted_mask, (target_width, target_height))

                # Create the segmented image by applying the binary mask.
                segmented_image = cv2.bitwise_and(image, image, mask=predicted_mask)

                # --------- Cropping the segmented image ---------
                # Find the non-zero (white) regions in the mask.
                coords = cv2.findNonZero(predicted_mask)
                if coords is not None:
                    # Get bounding box coordinates around the segmented region.
                    x, y, w, h = cv2.boundingRect(coords)
                    # Crop the segmented image to the bounding box.
                    cropped_image = segmented_image[y:y + h, x:x + w]
                else:
                    # If no non-zero pixels are found, fall back to the original segmented image.
                    cropped_image = segmented_image
                # -----------------------------------------------
                resized_image = cv2.resize(cropped_image, (480, 480), interpolation=cv2.INTER_LINEAR)

                return resized_image, predicted_mask, segmented_image

            class DoubleConv(nn.Module):
                def __init__(self, in_channels, out_channels):  # Use __init__ instead of _init_
                    super(DoubleConv, self).__init__()
                    self.double_conv = nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True)
                    )

                def forward(self, x):
                    return self.double_conv(x)

            class UNet(nn.Module):
                def __init__(self, n_channels, n_classes):  # Use __init__ instead of _init_
                    super(UNet, self).__init__()
                    self.inc = DoubleConv(n_channels, 64)
                    self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
                    self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
                    self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
                    self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(512, 1024))
                    self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
                    self.conv1 = DoubleConv(1024, 512)
                    self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
                    self.conv2 = DoubleConv(512, 256)
                    self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
                    self.conv3 = DoubleConv(256, 128)
                    self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
                    self.conv4 = DoubleConv(128, 64)
                    self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

                def forward(self, x):
                    # Encoder
                    x1 = self.inc(x)
                    x2 = self.down1(x1)
                    x3 = self.down2(x2)
                    x4 = self.down3(x3)
                    x5 = self.down4(x4)
                    # Decoder with skip connections
                    x = self.up1(x5)
                    x = torch.cat([x, x4], dim=1)
                    x = self.conv1(x)
                    x = self.up2(x)
                    x = torch.cat([x, x3], dim=1)
                    x = self.conv2(x)
                    x = self.up3(x)
                    x = torch.cat([x, x2], dim=1)
                    x = self.conv3(x)
                    x = self.up4(x)
                    x = torch.cat([x, x1], dim=1)
                    x = self.conv4(x)
                    logits = self.outc(x)
                    return logits

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            model_path = 'unet_model14.pth'

            model = UNet(n_channels=3, n_classes=1).to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            print(f"Model loaded from {model_path}")
            resized_image, binary_mask, segmented_mask = get_finger_from_image(image_path, model, device)

            return resized_image, binary_mask, segmented_mask

            # for counter in range(1, 142 + 1):
            #     resized_image, binary_mask, segmented_mask = get_finger_from_image(
            #         f"ValidDataset/finger-{counter}.jpeg", model, device)
            #     resized_destfile = f"SegmentedDataset/finger-{counter}-resized_images.png"
            #     binary_destfile = f"SegmentedDataset/finger-{counter}-binary_mask.png"
            #     seg_destfile = f"SegmentedDataset/finger-{counter}-segmented_mask.png"
            #
            #     cv2.imwrite(resized_destfile, resized_image)
            #     cv2.imwrite(binary_destfile, binary_mask)
            #     cv2.imwrite(seg_destfile, segmented_mask)
            #
            #     print(seg_destfile, " Written")

    def munitia_extraction_image_directory(self, src_folder=None, dest_folder=None, force=True):
        if src_folder is None:
            src_folder = self.directories[4]

        gabor_dest_folder = self.directories[8]
        thined_dest_folder = self.directories[9]
        munitia_dest_folder = self.directories[10]

        for file in os.listdir(src_folder):

            src_path = os.path.join(src_folder, file)

            image = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
            if image is not None:
                self.set_fingerprint_pipeline(image)
                segmented_img, orientation_img, gabor_img, thin_image, minutias = self.set_fingerprint_pipeline(image)

                cv2.imwrite(os.path.join(gabor_dest_folder, file), gabor_img)
                cv2.imwrite(os.path.join(thined_dest_folder, file), thin_image)
                cv2.imwrite(os.path.join(munitia_dest_folder, file), minutias)

            else:
                print(f"Warning: Could not read {src_path} as an image.")

    def skeletonize(self, image_input):
        """
        https://scikit-image.org/docs/dev/auto_examples/edges/plot_skeleton.html
        Skeletonization reduces binary objects to 1 pixel wide representations.
        skeletonize works by making successive passes of the image. On each pass, border pixels are identified
        and removed on the condition that they do not break the connectivity of the corresponding object.
        :param image_input: 2d array uint8
        :return:
        """
        image = np.zeros_like(image_input)
        image[image_input == 0] = 1.0
        output = np.zeros_like(image_input)

        skeleton = skelt(image)

        """uncomment for testing"""
        # thinned = thin(image)
        # thinned_partial = thin(image, max_iter=25)
        #
        # def minu_(skeleton, name):
        #     cv.imshow('thin_'+name, output)
        #     cv.bitwise_not(output, output)
        #     minutias = calculate_minutiaes(output, kernel_size=5); cv.imshow('minu_'+name, minutias)
        # # minu_(output, 'skeleton')
        # # minu_(output, 'thinned')
        # # minu_(output, 'thinned_partial')
        # # cv.waitKeyEx()

        output[skeleton] = 255
        cv2.bitwise_not(output, output)

        return output

    def thinning_morph(self, image, kernel):
        """
        Thinning image using morphological operations
        :param image: 2d array uint8
        :param kernel: 3x3 2d array unint8
        :return: thin images
        """
        thining_image = np.zeros_like(image)
        img = image.copy()

        while 1:
            erosion = cv2.erode(img, kernel, iterations=1)
            dilatate = cv2.dilate(erosion, kernel, iterations=1)

            subs_img = np.subtract(img, dilatate)
            cv2.bitwise_or(thining_image, subs_img, thining_image)
            img = erosion.copy()

            done = (np.sum(img) == 0)

            if done:
                break

        # shift down and compare one pixel offset
        down = np.zeros_like(thining_image)
        down[1:-1, :] = thining_image[0:-2, ]
        down_mask = np.subtract(down, thining_image)
        down_mask[0:-2, :] = down_mask[1:-1, ]
        cv2.imshow('down', down_mask)

        # shift right and compare one pixel offset
        left = np.zeros_like(thining_image)
        left[:, 1:-1] = thining_image[:, 0:-2]
        left_mask = np.subtract(left, thining_image)
        left_mask[:, 0:-2] = left_mask[:, 1:-1]
        cv2.imshow('left', left_mask)

        # combine left and down mask
        cv2.bitwise_or(down_mask, down_mask, thining_image)
        output = np.zeros_like(thining_image)
        output[thining_image < 250] = 255

        return output

    def minutiae_at(self, pixels, i, j, kernel_size):
        """
        https://airccj.org/CSCP/vol7/csit76809.pdf pg93
        Crossing number methods is a really simple way to detect ridge endings and ridge bifurcations.
        Then the crossing number algorithm will look at 3x3 pixel blocks:

        if middle pixel is black (represents ridge):
        if pixel on boundary are crossed with the ridge once, then it is a possible ridge ending
        if pixel on boundary are crossed with the ridge three times, then it is a ridge bifurcation

        :param kernel_size:
        :param pixels:
        :param i:
        :param j:
        :return:
        """
        # if middle pixel is black (represents ridge)
        if pixels[i][j] == 1:

            if kernel_size == 3:
                cells = [(-1, -1), (-1, 0), (-1, 1),  # p1 p2 p3
                         (0, 1), (1, 1), (1, 0),  # p8    p4
                         (1, -1), (0, -1), (-1, -1)]  # p7 p6 p5
            else:
                cells = [(-2, -2), (-2, -1), (-2, 0), (-2, 1), (-2, 2),  # p1 p2   p3
                         (-1, 2), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0),  # p8      p4
                         (2, -1), (2, -2), (1, -2), (0, -2), (-1, -2), (-2, -2)]  # p7 p6   p5

            values = [pixels[i + l][j + k] for k, l in cells]

            # count crossing how many times it goes from 0 to 1
            crossings = 0
            for k in range(0, len(values) - 1):
                crossings += abs(values[k] - values[k + 1])
            crossings //= 2

            # if pixel on boundary are crossed with the ridge once, then it is a possible ridge ending
            # if pixel on boundary are crossed with the ridge three times, then it is a ridge bifurcation
            if crossings == 1:
                return "ending"
            if crossings == 3:
                return "bifurcation"

        return "none"

    def calculate_minutiaes(self, im, kernel_size=3):
        biniry_image = np.zeros_like(im)
        biniry_image[im < 10] = 1.0
        biniry_image = biniry_image.astype(np.int8)

        (y, x) = im.shape
        result = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
        colors = {"ending": (150, 0, 0), "bifurcation": (0, 150, 0)}

        # iterate each pixel minutia
        for i in range(1, x - kernel_size // 2):
            for j in range(1, y - kernel_size // 2):
                minutiae = self.minutiae_at(biniry_image, j, i, kernel_size)
                if minutiae != "none":
                    cv2.circle(result, (i, j), radius=2, color=colors[minutiae], thickness=2)

        return result

    def munitia_extraction(self, image):
        if image is not None:
            self.set_fingerprint_pipeline(image)
            # First, obtain a thinned (skeletonized) version of the image.
            thin_image = self.skeletonize(image)
            # Extract minutiae from the skeletonized image.
            minutiae_image = self.calculate_minutiaes(thin_image)
            # Save the minutiae image.
            return minutiae_image
            # cv2.imwrite(dest_path, minutiae_image)
        else:
            print(f"Warning: Could not read as an image.")
        # Can you merge that code here??

    def frequest(self, im, orientim, kernel_size, minWaveLength, maxWaveLength):
        """
        Based on https://pdfs.semanticscholar.org/ca0d/a7c552877e30e1c5d87dfcfb8b5972b0acd9.pdf pg.14
        Function to estimate the fingerprint ridge frequency within a small block
        of a fingerprint image.
        An image block the same size as im with all values set to the estimated ridge spatial frequency.  If a
        ridge frequency cannot be found, or cannot be found within the limits set by min and max Wavlength freqim is set to zeros.
        """
        rows, cols = np.shape(im)

        # Find mean orientation within the block. This is done by averaging the
        # sines and cosines of the doubled angles before reconstructing the angle again.
        cosorient = np.cos(2 * orientim)  # np.mean(np.cos(2*orientim))
        sinorient = np.sin(2 * orientim)  # np.mean(np.sin(2*orientim))
        block_orient = math.atan2(sinorient, cosorient) / 2

        # Rotate the image block so that the ridges are vertical
        rotim = scipy.ndimage.rotate(im, block_orient / np.pi * 180 + 90, axes=(1, 0), reshape=False, order=3,
                                     mode='nearest')

        # Now crop the image so that the rotated image does not contain any invalid regions.
        cropsze = int(np.fix(rows / np.sqrt(2)))
        offset = int(np.fix((rows - cropsze) / 2))
        rotim = rotim[offset:offset + cropsze][:, offset:offset + cropsze]

        # Sum down the columns to get a projection of the grey values down the ridges.
        ridge_sum = np.sum(rotim, axis=0)
        dilation = scipy.ndimage.grey_dilation(ridge_sum, kernel_size, structure=np.ones(kernel_size))
        ridge_noise = np.abs(dilation - ridge_sum);
        peak_thresh = 2;
        maxpts = (ridge_noise < peak_thresh) & (ridge_sum > np.mean(ridge_sum))
        maxind = np.where(maxpts)
        _, no_of_peaks = np.shape(maxind)

        # Determine the spatial frequency of the ridges by dividing the
        # distance between the 1st and last peaks by the (No of peaks-1). If no
        # peaks are detected, or the wavelength is outside the allowed bounds, the frequency image is set to 0
        if (no_of_peaks < 2):
            freq_block = np.zeros(im.shape)
        else:
            waveLength = (maxind[0][-1] - maxind[0][0]) / (no_of_peaks - 1)
            if waveLength >= minWaveLength and waveLength <= maxWaveLength:
                freq_block = 1 / np.double(waveLength) * np.ones(im.shape)
            else:
                freq_block = np.zeros(im.shape)
        return (freq_block)

    def ridge_freq(self, im, mask, orient, block_size, kernel_size, minWaveLength, maxWaveLength):
        # Function to estimate the fingerprint ridge frequency across a
        # fingerprint image.
        rows, cols = im.shape
        freq = np.zeros((rows, cols))

        for row in range(0, rows - block_size, block_size):
            for col in range(0, cols - block_size, block_size):
                image_block = im[row:row + block_size][:, col:col + block_size]
                angle_block = orient[row // block_size][col // block_size]
                if angle_block:
                    freq[row:row + block_size][:, col:col + block_size] = self.frequest(image_block, angle_block,
                                                                                        kernel_size,
                                                                                        minWaveLength, maxWaveLength)

        freq = freq * mask
        freq_1d = np.reshape(freq, (1, rows * cols))
        ind = np.where(freq_1d > 0)
        ind = np.array(ind)
        ind = ind[1, :]
        non_zero_elems_in_freq = freq_1d[0][ind]
        medianfreq = np.median(non_zero_elems_in_freq) * mask

        return medianfreq

    def set_fingerprint_pipeline(self, input_img):
        block_size = 16

        # ----------------------------
        # Step 1: Threshold (for visualization)
        # ----------------------------
        # Use THRESH_BINARY + THRESH_OTSU to automatically determine threshold value.
        _, threshold_im = cv2.threshold(input_img, 127, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # cv2.imshow('Color Threshold', threshold_im)
        # cv2.waitKey(0)
        # print("Step 1: Threshold done")

        # ----------------------------
        # Step 2: ROI and Normalization
        # ----------------------------
        segmented_img, normim, mask = self.create_segmented_and_variance_images(input_img, block_size, 0.1)
        # cv2.imshow("Segmented Image", segmented_img)
        # cv2.waitKey(0)
        # print("Step 2: Segmentation done")

        # ----------------------------
        # Step 3: Orientation Estimation
        # ----------------------------
        angles = self.calculate_angles(input_img, W=block_size, smoth=False)
        orientation_img = self.visualize_angles(segmented_img, mask, angles, W=block_size)
        # cv2.imshow("Orientation Image", orientation_img)
        # cv2.waitKey(0)
        # print("Step 3: Orientation estimation done")

        # ----------------------------
        # Step 4: Ridge Frequency Estimation
        # ----------------------------
        freq = self.ridge_freq(normim, mask, angles, block_size, kernel_size=5, minWaveLength=5, maxWaveLength=15)

        # ----------------------------
        # Step 5: Gabor Filtering
        # ----------------------------
        gabor_img = self.gabor_filter(normim, angles, freq)
        # cv2.imshow("Gabor Filtered Image", gabor_img)
        # cv2.waitKey(0)
        # print("Step 5: Gabor filtering done")

        # ----------------------------
        # Step 6: Thinning / Skeletonization
        # ----------------------------
        thin_image = self.skeletonize(gabor_img)
        # cv2.imshow("Thinned (Skeletonized) Image", thin_image)
        # cv2.waitKey(0)
        # print("Step 6: Skeletonization done")

        # ----------------------------
        # Step 7: Minutiae Extraction
        # ----------------------------
        minutias = self.calculate_minutiaes(thin_image)
        # If your function returns an image with marked minutiae, it will be visualized.
        # cv2.imshow("Minutiae Image", minutias)
        # cv2.waitKey(0)
        # print("Step 7: Minutiae extraction done")

        output_imgs = [
            input_img,
            segmented_img,
            orientation_img,
            gabor_img,
            thin_image,
            minutias,
        ]

        # Convert grayscale images (2D) to BGR for proper display if needed.
        for i in range(len(output_imgs)):
            if len(output_imgs[i].shape) == 2:
                output_imgs[i] = cv2.cvtColor(output_imgs[i], cv2.COLOR_GRAY2BGR)

        return segmented_img, orientation_img, gabor_img, thin_image, minutias

#
# class FingerPrint_Unet_Preprocess:
#     def __init__(self, input_shape=(256, 256, 1)):
#         self.input_shape = input_shape
#         self.model = self._build_unet()
#
#     def _build_unet(self):
#         """Build U-Net architecture"""
#         inputs = Input(self.input_shape)
#
#         # Encoder
#         conv1 = Conv2D(64, 3, activation='relu', padding='same')(inputs)
#         conv1 = Conv2D(64, 3, activation='relu', padding='same')(conv1)
#         pool1 = MaxPooling2D(pool_size=(2, 2))(conv1)
#
#         conv2 = Conv2D(128, 3, activation='relu', padding='same')(pool1)
#         conv2 = Conv2D(128, 3, activation='relu', padding='same')(conv2)
#         pool2 = MaxPooling2D(pool_size=(2, 2))(conv2)
#
#         # Bridge
#         conv3 = Conv2D(256, 3, activation='relu', padding='same')(pool2)
#         conv3 = Conv2D(256, 3, activation='relu', padding='same')(conv3)
#
#         # Decoder
#         up1 = concatenate([Conv2DTranspose(128, 2, strides=(2, 2), padding='same')(conv3), conv2], axis=3)
#         conv4 = Conv2D(128, 3, activation='relu', padding='same')(up1)
#         conv4 = Conv2D(128, 3, activation='relu', padding='same')(conv4)
#
#         up2 = concatenate([Conv2DTranspose(64, 2, strides=(2, 2), padding='same')(conv4), conv1], axis=3)
#         conv5 = Conv2D(64, 3, activation='relu', padding='same')(up2)
#         conv5 = Conv2D(64, 3, activation='relu', padding='same')(conv5)
#
#         outputs = Conv2D(1, 1, activation='sigmoid')(conv5)
#
#         model = Model(inputs=[inputs], outputs=[outputs])
#         model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
#         return model
#
#     def preprocess_image(self, image):
#         """Preprocess single image"""
#         # Resize if needed
#         if image.shape[:2] != self.input_shape[:2]:
#             image = cv2.resize(image, self.input_shape[:2])
#
#         # Normalize to [0,1]
#         image = image.astype('float32') / 255.0
#
#         # Add channel dimension if needed
#         if len(image.shape) == 2:
#             image = np.expand_dims(image, axis=-1)
#
#         return image
#
#     def prepare_data(self, images, masks=None):
#         """Prepare batch of images and masks"""
#         processed_images = np.array([self.preprocess_image(img) for img in images])
#         if masks is not None:
#             processed_masks = np.array([self.preprocess_image(mask) for mask in masks])
#             return processed_images, processed_masks
#         return processed_images
#
#     def train(self, x_train, y_train, x_val, y_val, epochs=50, batch_size=8, checkpoint_path='fingerprint_model'):
#         """Train the model with checkpointing"""
#         # Create checkpoint directory if it doesn't exist
#         os.makedirs(checkpoint_path, exist_ok=True)
#
#         # Callbacks
#         checkpoint = ModelCheckpoint(
#             os.path.join(checkpoint_path, 'model_{epoch:02d}.h5'),
#             save_best_only=True,
#             monitor='val_loss'
#         )
#         early_stopping = EarlyStopping(
#             monitor='val_loss',
#             patience=10,
#             restore_best_weights=True
#         )
#
#         # Train
#         history = self.model.fit(
#             x_train, y_train,
#             batch_size=batch_size,
#             epochs=epochs,
#             validation_data=(x_val, y_val),
#             callbacks=[checkpoint, early_stopping]
#         )
#
#         return history
#
#     def save_model(self, filepath):
#         """Save the model"""
#         self.model.save(filepath)
#         print(f"Model saved to {filepath}")
#
#     def load_model(self, filepath):
#         """Load a saved model"""
#         self.model = tf.keras.models.load_model(filepath)
#         print(f"Model loaded from {filepath}")
#
#     def resume_training(self, checkpoint_path, x_train, y_train, x_val, y_val,
#                         initial_epoch, epochs=50, batch_size=8):
#         """Resume training from a checkpoint"""
#         self.load_model(checkpoint_path)
#         return self.train(x_train, y_train, x_val, y_val,
#                           epochs=epochs, batch_size=batch_size)
#
#     def test(self, test_image, output_path=None):
#         """Test single image and generate binary mask"""
#         # Preprocess
#         processed = self.preprocess_image(test_image)
#         processed = np.expand_dims(processed, axis=0)
#
#         # Predict
#         prediction = self.model.predict(processed)[0]
#
#         # Post-process
#         binary_mask = (prediction > 0.5).astype(np.uint8) * 255
#
#         # Remove extra dimension
#         binary_mask = np.squeeze(binary_mask)
#
#         # Save if path provided
#         if output_path:
#             cv2.imwrite(output_path, binary_mask)
#
#         return binary_mask
